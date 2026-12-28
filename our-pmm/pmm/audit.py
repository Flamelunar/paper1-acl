"""Offline validation using only records, tokenizer and stored model files."""
from dataclasses import asdict
from statistics import mean
from collections import Counter
from math import isclose
import json
import torch
from transformers import AutoTokenizer
from safetensors import safe_open
from actor import SEARCH
from planning import choose
from fit import adapter, STAGES
from corpus import MODEL, RUNS, records, read, sha, PROJECT
from data import check, datasets, grpo_schedule, SEED, normalize, SFT, GRPO, read_rows
from policy import request, parse_sample
from supervision import encode, views, sft_instruction
from transition import EVIDENCE, PROMPT_ID, instruction
from train import lr_at


def main():
    s,g,bias=datasets()
    print('SFT',len(s),'GRPO',len(g),'turns',dict(Counter(x['original_turn'] for x in g)))
    test=[r['scenario'] for r in records('Eval')]
    bg={' '.join(x['background'].lower().split()) for x in test}
    check(all(normalize(x) not in bg for f in (SFT,GRPO) for x in read_rows(f)),'Eval overlap')
    from corpus import verify_world
    from protocol import enc,labels,chat
    verify_world()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    print('Template',tok.decode(chat(tok,'audit'))[-56:])
    for i,j in enumerate(labels(tok)):
        check(enc(tok,'State: '+str(i))==enc(tok,'State: ')+[j],'label boundary')
    counts=Counter()
    for r in s:
        for kind,x,b,w in views(tok,r):
            encode(tok,x,b)
            counts[kind]+=1
    check(counts==dict(direct=11000,static=3000,history=3000,simulation=1500,local=1500),'SFT views')
    for x,b in grpo_schedule(g):
        check(b==64 and request(x,b)==instruction(x,b),'GRPO request')
        encode(tok,x,0,instruction)
    print('Qwen3.5 training data PASS',counts)

if __name__=='__main__':
    main()
