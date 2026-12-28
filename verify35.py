"""Offline contracts. No optimizer steps and no writes to checkpoints."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'our-pmm/pmm'))
import inference as run
from planning import select, Config
from Baseline7_SFT_GRPO import official as tr
from transformers import AutoTokenizer
from types import SimpleNamespace
from unittest.mock import patch
from protocol import chat,labels,enc
from corpus import verify_world
from Baseline6_SFT.train import examples

def test():
    verify_world()
    datasets=tr.core.splits()
    assert len(examples(datasets['Train']))==19244
    train=tr.sample_train.selected(datasets['Train'])
    assert len(train)==500
    for name,n in [('ctom',525),('daily',525),('inspired',99),('dev',200)]:
        rows=list(run.cases(name))
        assert len(rows)==n==len({k for k,_ in rows})
        for i,s in rows:
            for role in ('persuader','persuadee'):
                run.direct.prompt(dict(scenario=s,dialogue=[]),role,1)
    for name in run.METHODS[:5]:run.run_v4.load_v4_method(name)
    tok=AutoTokenizer.from_pretrained(run.MODEL,local_files_only=True)
    for j,label in enumerate(labels(tok)):assert enc(tok,'State: '+str(j))==enc(tok,'State: ')+[label]
    assert '<think>\n\n</think>' in tok.decode(chat(tok,'Hello'))
    judge=AutoTokenizer.from_pretrained(run.evaluate.SPEC['model'],local_files_only=True)
    assert all(len(judge.encode(x,add_special_tokens=False))==1 for x in [' true',' false'])
    for w in range(1,5):
        for d in range(1,5):
            for t in range(1,5):
                act=dict(utterance='persuader: hello')
                fake=SimpleNamespace(roots=lambda *a:[[act]*w],predict=lambda q:[[.2]*5]*len(q),
                       simulate=lambda q:['reply']*len(q),continue_paths=lambda q,*a:[act]*len(q))
                r=select(fake,[dict(scenario=train[0],dialogue=['a','b']*(t-1))],t,101,
                         Config(mode='tree',width=w,depth=d))[0]
                assert r['trace']['selected']==0
                if w>1:assert r['trace']['matched_depth']==min(d,5-t)
    for sender in ['Qwen2.5-7B-Instruct','Qwen3.5-9B','Olmo-3-7B-Instruct']:
        tok=AutoTokenizer.from_pretrained(Path(run.CFG['persuader']).parent/sender,local_files_only=True)
        chat_input=[dict(role='user',content='Hello')]
        start=tok.apply_chat_template(chat_input,add_generation_prompt=True,return_dict=False,enable_thinking=False)
        full=tok.apply_chat_template(chat_input+[dict(role='assistant',content='persuader: Hello')],
                                     add_generation_prompt=False,return_dict=False,enable_thinking=False)
        assert full[:len(start)]==start and tok.eos_token_id in full[len(start):]
        unit=tok.encode('hello',add_special_tokens=False)+[tok.eos_token_id]
        trainer=SimpleNamespace(state=SimpleNamespace(global_step=0),_generate_single_turn=lambda *a:([unit]*8,None))
        rx=SimpleNamespace(speak=lambda *a:[dict(utterance='persuadee: maybe')]*8)
        with patch.object(tr,'self_report',lambda *a:[.2,.8]*4):
            out=tr.DialogueRollout(train,rx,tok)(['0']*8,trainer)
        assert out['trajectory_reward']==[0,1]*4
        assert all(sum(m)==4*len(unit)<len(m)==len(y) for m,y in zip(out['env_mask'],out['completion_ids'],strict=True))
    with patch.dict(os.environ,{'ACCELERATE_USE_CPU':'true'}):
        cfg=tr.config()
    assert cfg.loss_type=='grpo' and cfg.generation_batch_size==cfg.num_generations==8
    print('PASS: splits, senders, 64 search settings, tokenizer boundaries, TRL masks and G8')

if __name__=='__main__':test()
