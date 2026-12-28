"""Load structured SFT and matched GRPO targets. This module never reads Dev, Eval or the old label pool."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import re

from corpus import PROJECT
from learning import offsets
import random

SFT=PROJECT/'data/sft.jsonl'
GRPO=PROJECT/'data/grpo.jsonl'
SEED=101
BUDGETS=((64,1000),)
LR_HORIZON=3000
DIGESTS={'sft':'45ced84b08dde49c4af9793a5454ca2529c74c0fa31cef1bd1452b55348b7a20',
         'grpo':'010acc20f209b578615e04271e723e164a74692ffbea23c34d929f26ce5a9724'}
SIZES = dict(direct=11000, static=3000, history=3000, simulation=1500, local=1500)
PUBLIC = {'background', 'goal', 'domain', 'persuader', 'persuadee'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def direction(prev, state):
    if prev is None:
        return None
    return 'down' if state < prev else 'up' if state > prev else 'same'


def fields(r):
    return r['target'] if 'target' in r else r['reference']


def check_row(r):
    x, y, t, key = r['input'], fields(r), r['turn'], r['id']
    check(r['schema_version']==4,key)
    check(r['train_index'] >= 0 and key == f"Train-{r['train_index']}-{t-1}", key)
    check(1 <= t <= 4 and set(x) == {'context','history','candidate'} and
          set(x['context']) == PUBLIC and x['candidate'].strip(), key)
    h = x['history']
    check(len(h) == 2*t-2 and all(z.startswith(('persuader: ', 'persuadee: ')[i%2])
                                      for i,z in enumerate(h)), key)
    p, s = y['previous_state'], y['acceptance_state']
    check(type(s) is int and 0 <= s <= 4 and y['predicted_reply'].strip(), key)
    check((p is None) if t == 1 else (type(p) is int and 0 <= p <= 4), key)
    check(y['change'] == direction(p,s) and y['delta'] == (None if p is None else s-p), key)
    if t == 1:
        cue = y['initial']
        check(cue['source'] in ('preventive','generative') and
              all(cue[n].strip().lower() not in ('','none','none.') for n in ('belief','desire'))
              and 'concern' not in y and y['previous_source'] is None, key)
    else:
        c = y['concern']
        check('initial' not in y and y['previous_source'] in ('original','supplement') and
              (c is None or (type(c) is str and 1 <= len(c.split()) <= 12 and
               not re.search(r'[\r\n:|{}<>]', c) and c.strip() not in ('-', '...'))),key)


def example(r):
    y, a = fields(r), r['input']
    cue = y.get('initial')
    result=dict(key=r['id'], scenario=a['context'], history=a['history'],
                action='persuader: '+a['candidate'], reply=y['predicted_reply'],
                state=y['acceptance_state'], previous=y['previous_state'], change=y['change'],
                concern=y.get('concern'), original_turn=r['turn'], auxiliary=r.get('auxiliary'),
                auxiliary_epoch2=r.get('auxiliary_epoch2'),
                analysis=('Belief: '+cue['belief']+'\nDesire: '+cue['desire']) if cue else None)

    if 'sequence' in r:
        result['sequence']=r['sequence']
    return result


def alternate(x):
    spec=x['auxiliary']
    if spec['kind']=='local':
        n=2*spec['keep_turns']
        check(0<n<len(x['history']),x['key'])
        return dict(x,history=x['history'][-n:])
    if spec['kind']=='simulation':
        n=2*spec['simulated_turns']
        check(0<n<=len(x['history']),x['key'])
        return dict(x,history=x['history'][:-n],simulated=x['history'][-n:])
    raise ValueError(spec)

def training_profile(rows):
    # Resubstitution is a descriptive diagnostic, not a held-out benchmark.
    hist=defaultdict(Counter)
    skipped=[]
    for x in rows:
        hist[1+len(x['history'])//2][x['state']]+=1
        if not x['analysis']:
            skipped.append(x['key'])
    return dict(n=len(rows),state_counts_by_turn={str(t):[h[k] for k in range(5)]
          for t,h in sorted(hist.items())},excluded_cues_only=skipped,
          turn_only_in_sample_accuracy=sum(max(h.values()) for h in hist.values())/len(rows))

def normalize(row):
    return ' '.join(row['input']['context']['background'].lower().split())



def datasets():
    check(sha(SFT)==DIGESTS['sft'] and sha(GRPO)==DIGESTS['grpo'],'training data hash changed')
    sft,grpo=read_rows(SFT),read_rows(GRPO)
    check(len(sft)==11000 and len({x['train_index'] for x in sft})==3000,'v4 SFT coverage')
    check(len({x['id'] for x in grpo})==1000 and len(grpo)==1000 and
          Counter(Counter(x['train_index'] for x in grpo).values())=={2:500} and
          Counter(x['turn'] for x in grpo)=={i:250 for i in range(1,5)},'v2 GRPO coverage')
    for key in (lambda r:r['train_index'],normalize):
        check(not {key(x) for x in sft}.intersection(key(x) for x in grpo),'SFT/GRPO overlap')
    rows=[]
    for r in grpo:
        a,y=r['input'],r['reference']
        check(r['id']==f"Train-{r['train_index']}-{r['turn']-1}" and
              len(a['history'])==2*(r['turn']-1) and type(y['acceptance_state']) is int and
              y['acceptance_state'] in range(5) and y['predicted_reply'].strip(), r['id'])
        rows.append(dict(key=r['id'],original_turn=r['turn'],scenario=a['context'],
                         history=a['history'],action='persuader: '+a['candidate'],
                         state=y['acceptance_state'],reply=y['predicted_reply']))
    for r in sft:
        check_row(r)
    examples=list(map(example,sft))
    return examples,rows,offsets(training_profile(examples))


def grpo_schedule(rows):
    tasks=[]
    for i,(budget,size) in enumerate(BUDGETS):
        order=list(rows)
        random.Random(SEED+i).shuffle(order)
        tasks.extend((r,budget) for r in order[:size])
    return tasks
