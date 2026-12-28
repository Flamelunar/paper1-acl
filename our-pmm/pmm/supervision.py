"""Historical SFT uses the original prompt. GRPO uses the transition prompt. All labels occur only on the answer side."""
import re

import torch
import torch.nn.functional as F

from protocol import RUBRIC, TAIL, context, prompt
from protocol import enc, labels, chat, target, compact, score, INJECTED
from learning import rps
from data import alternate, check, SIZES

SHARES = dict(direct=.50, static=.15, history=.15, simulation=.10, local=.10)
TRANSITION = .25
DOWN_WEIGHT = 2.
FOLLOW = re.compile(r'Previous: ([0-4])\nConcern: ([^\n]+)\n(State: .+)',re.S)


def turn(x):
    # Only used for the prior correction in the loss, never to render a prompt.
    return x['original_turn']


def sft_instruction(x,budget):
    if not budget:
        return prompt(x,0)
    check(budget==64,'v4 budgets are 64 and 0')
    if not x['history']:
        task=('Predict one likely current belief and desire. Prefer a reason for keeping the '
              'current choice if evident, otherwise use a concern or goal about the proposed option. '
              'Use at most 64 tokens for these two lines.')
        layout='Belief: ...\nDesire: ...'
    else:
        task=('Infer the 0-4 stance of the last observed recipient reply. Predict the main '
              'remaining concern, condition or need the recipient will voice in the NEXT reply '
              'in at most 12 words, or none if no issue is expressed. An objection may persist, '
              'change or worsen. Use at most 64 tokens for these two lines.')
        layout='Previous: <digit>\nConcern: <short phrase or none>'
    return (RUBRIC+'\n'+task+' Forecast the NEXT stance and reply to the exact candidate. '
            'Do not assume progress from the turn number or invent future turns. '
            'Output exactly these lines:\n'+layout+'\n'+TAIL+'\nInput: '+context(x))


def answer(x,budget):
    if not budget:
        return target(x,0)
    check(budget==64,'unsupported budget')
    if not x['history']:
        prefix=compact(x['analysis'])
    else:
        check(x['previous'] is not None,x['key'])
        prefix=f"Previous: {x['previous']}\nConcern: {x['concern'] or 'none'}"
    return prefix+'\n'+target(x,0)


def parse(tok,x,text,budget,done):
    if re.search(r'(?i)\b(?:previous|concern)\s*:',text.partition('\nReply:')[2]):
        done=False
    if not budget or not x['history']:
        parts=score(tok,x,text,budget,done,1.)
    else:
        check(budget==64,'unsupported budget')
        m=FOLLOW.fullmatch(text.strip()) if done else None
        c=m[2].strip() if m else ''
        valid=bool(c and len(c.split())<=12 and c not in ('...','…','-') and not INJECTED.search(c)
                   and not re.search(r'(?i)\b(?:previous|concern)\s*:',c))
        parts=score(tok,x,m[3] if valid else '',0,done,1.)
        length=len(enc(tok,text.strip().split('\nState:')[0])) if valid else 0
        parts.update(analysis_tokens=length,within=int(parts['valid'] and length<=budget))
    parts.pop('total')
    return parts


def views(tok,x):
    yield 'direct',x,0,SHARES['direct']
    spec=x['auxiliary']
    kind=spec['kind']
    if kind=='none':
        return
    view=alternate(x) if kind in ('local','simulation') else x
    yield kind,view,spec['budget'],SHARES[kind]*SIZES['direct']/SIZES[kind]


def encode(tok,x,b,render=sft_instruction):
    pre=chat(tok,render(x,b))
    text=answer(x,b)
    suffix=enc(tok,text)+[tok.eos_token_id]
    marker=f"State: {x['state']}\nReply:"
    left,sep,_=text.partition(marker)
    check(bool(sep),x['key'])
    before=enc(tok,left+'State: ')
    k=len(before)
    check(suffix[:k]==before and suffix[k]==labels(tok)[x['state']],x['key'])
    return pre+suffix,len(pre),k


def change_loss(z,prev,gold):
    """NLL of the total mass on the correct side of the previous label."""
    if prev is None:
        return z.new_zeros(())
    valid=z[:prev] if gold<prev else z[prev+1:] if gold>prev else z[prev:prev+1]
    return z.logsumexp(-1)-valid.logsumexp(-1)


def field_loss(logits,targets,k,digit_ids,x,bias,transition=True):
    # Mask the prompt and exclude the state digit from ordinary free-text CE.
    digits=logits[k,digit_ids]
    text=F.cross_entropy(logits,targets,reduction='none')
    syntax=logits[k].logsumexp(-1)-digits.logsumexp(-1)
    lm=(text[:k].sum()+text[k+1:].sum()+syntax)/len(text)
    shift=bias[str(turn(x))]
    z=digits+digits.new_tensor([0.,0.,0.,shift,shift])
    gold=x['state']
    state=-z.log_softmax(-1)[gold]+rps(z,gold)
    movement=change_loss(z,x.get('previous'),gold) if transition else z.new_zeros(())
    weight=DOWN_WEIGHT if x.get('change')=='down' else 1.
    return lm+.5*state+TRANSITION*weight*movement, movement


def supervised_loss(model,tok,x,b,bias,transition=True,render=sft_instruction):
    ids,start,k=encode(tok,x,b,render)
    seq=torch.tensor([ids],device=model.device)
    z=model(input_ids=seq,use_cache=False,logits_to_keep=len(ids)-start+1).logits[0,:-1].float()
    return field_loss(z,seq[0,start:],k,labels(tok),x,bias,transition)


def sft_step(model,tok,rows,bias):
    model.train()
    info=dict(loss=0.,views=[],updates=1,transition_nll_sum=0.,transitions=0)
    for row in rows:
        for kind,x,b,w in views(tok,row):
            loss,movement=supervised_loss(model,tok,x,b,bias)
            scaled=loss*(w/len(rows))
            scaled.backward()
            info['loss']+=scaled.item()
            info['views'].append(f'{kind}-{b}')
            if kind=='direct' and x['previous'] is not None:
                info['transition_nll_sum']+=movement.item()
                info['transitions']+=1
    return info
