"""Phase 1 credit on the v4 recipient interface. Only the answer contains labels."""
import torch
from transformers import GenerationConfig

from protocol import chat, stance_score
from train import PASSES, TAIL_CAP, update
from learning import ANCHOR, credit, policy, policy_loss, rps, state_offset
from data import check
from supervision import parse, supervised_loss
from transition import instruction, state_logits

GROUP = 8


def request(x, budget):
    check(budget==64, 'unexpected GRPO budget')
    text = instruction(x,64)
    header, marker, content = text.partition('\nInput: ')
    check(marker and 'at most 64 tokens' in header, 'v4 forecast format changed')
    # Only alter the instruction, never replace anything inside a dialogue.
    return header.replace('at most 64 tokens',f'at most {budget} tokens') + marker + content


def parse_sample(tok,x,text,budget,complete):
    # Keep v4 Belief/Desire and Previous/Concern grammar for the fixed cap.
    part=parse(tok,x,text,64,complete)
    part['within']=int(part['valid'] and part['analysis_tokens']<=budget)
    return part


@torch.no_grad()
def sample(model,tok,x,budget):
    model.eval()
    pre=chat(tok,request(x,budget))
    inp=torch.tensor([pre]*GROUP,device=model.device)
    stops=model.generation_config.eos_token_id
    cfg=GenerationConfig(max_new_tokens=budget+TAIL_CAP, do_sample=True, temperature=1.,
                         top_k=0, top_p=1., repetition_penalty=1., pad_token_id=tok.pad_token_id,
                         eos_token_id=stops, use_cache=True)
    seq=model.generate(input_ids=inp,attention_mask=torch.ones_like(inp),generation_config=cfg)
    actions=[]
    for ids in seq[:,len(pre):].tolist():
        end=next((i for i,v in enumerate(ids) if v in stops),None)
        done=end is not None
        if done:
            ids=ids[:end+1]
        text=tok.decode(ids[:-1] if done else ids,skip_special_tokens=False,
                        clean_up_tokenization_spaces=False)
        actions.append((pre+ids,len(pre),parse_sample(tok,x,text,budget,done)))
    check(len(actions)==GROUP, 'missing GRPO samples')
    return actions


def grpo_step(model,tok,x,budget,opt,bias,variant='full'):
    actions=sample(model,tok,x,budget)
    parts=[a[2] for a in actions]
    positions=[state_offset(tok,*a) for a in actions]
    gold=x['state']
    for p,k in zip(parts,positions,strict=True):
        if k is not None:
            p['commitment_correct']=(p['state']==4)==(gold==4)
            p['interest_correct']=(p['state']>=3)==(gold>=3)
            p['state_reward']=stance_score(p['state'],gold)

    def evaluate():
        return [policy(model,tok,ids,n,k) for (ids,n,_),k in zip(actions,positions,strict=True)]

    model.train()
    with torch.no_grad():
        old=evaluate()
        # Score the gain over the very same prompt that tree search will deploy.
        baseline=rps(state_logits(model,tok,x),gold)
        gains=[(baseline-rps(z,gold)).item() if z is not None else 0. for _,z in old]
        advantages=credit(parts,positions,gold,budget,gains)
        if variant=='no-analysis':
            advantages=[(st,0.,syn) for st,_,syn in advantages]
        effective=any(abs(a)>1.e-7 for vec in advantages for a in vec)
        if effective:
            model.set_adapter('reference',inference_mode=True)
            try:
                ref=[p for p,_ in evaluate()]
            finally:
                model.set_adapter('default')
            check(not any(p.requires_grad for n,p in model.named_parameters()
                          if '.reference.' in n),'trainable reference')
    anchors=[]
    for _ in range(PASSES if effective else 1):
        opt.zero_grad(set_to_none=True)
        if effective:
            for i,((ids,n,_),k) in enumerate(zip(actions,positions,strict=True)):
                now,_=policy(model,tok,ids,n,k)
                (policy_loss(now,old[i][0],ref[i],k,advantages[i],budget)/GROUP).backward()
        if variant=='no-anchor':
            if effective:
                update(model,opt)
                anchors.append(None)
            continue
        anchor,_=supervised_loss(model,tok,x,0,bias,transition=False,render=instruction)
        (ANCHOR*anchor).backward()
        anchors.append(anchor.item())
        update(model,opt)
    return dict(key=x['key'],reference_state=gold,budget=budget,components=parts,positions=positions,
                gains=gains,advantages=advantages,policy_update=effective,pair_update=False,
                anchor=anchors,updates=len(anchors),state_contrast=any(a for a,_,_ in advantages))
