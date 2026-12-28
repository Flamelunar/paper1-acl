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

def check_fast_paths():
    import torch
    from actor import Actor
    from Baseline2_CoT.prompt_v2 import short_plan
    from Baseline3_ToMAP import prompt_v2 as tomap
    assert short_plan("One. Two? Three! Four.")=="One. Two? Three!"
    assert short_plan("一。二。三。四。")=="一。 二。 三。"
    actor=Actor.__new__(Actor)
    actor.cfg=Config(width=3,wm_scenes=8)
    calls=[]
    def forward(items):
        calls.append(len(items))
        return items
    assert actor.per_scenario(list(range(27)),forward)==list(range(27))
    assert calls==[24,3]
    engine=run.direct.Engine()
    engine.encode=lambda prompts: SimpleInputs(input_ids=torch.ones(1,1,dtype=torch.long))
    windows=[]
    def gen(input_ids,generation_config):
        n=generation_config.max_new_tokens
        windows.append(n)
        return torch.ones(1,n+1,dtype=torch.long)
    engine.model=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=2),generate=gen)
    engine.tok=SimpleNamespace(pad_token_id=0,batch_decode=lambda *a,**k:["0"])
    actor.engine=engine
    row=dict(scenario=dict(background="test",goal="test",domain=["test"]),dialogue=[],trace=[])
    actions=[dict(utterance=str(i)) for i in range(3)]
    trace=actor.rank([row],[actions],101)[0]["trace"]
    assert windows==[128,256,512,1024,2048] and trace["parse_failure"]["reason"]=="no EOS"
    assert trace["selected"]==0
    engine.speak=lambda *a:[dict(utterance="test")]
    with patch.object(tomap.ctom,'generate',side_effect=[['["a","b","c","d","e"]'],['C']]):
        trace=tomap.ToMAPPrompt().reply(engine,[row],1,101)[0]["trace"]
        assert trace["selected"]=="C" and trace["selection_repair"]=="C"
    with patch.object(tomap.ctom,'generate',return_value=['{}']) as generate:
        trace=tomap.ToMAPPrompt().reply(engine,[row],1,101)[0]["trace"]
        assert "parse_failure" in trace and generate.call_count==5
    print("PASS: CoT cap, ToMAP retries, rank guard, WM batch order")


class SimpleInputs(dict):
    __getattr__=dict.__getitem__


def test():
    check_fast_paths()
    verify_world()
    datasets=tr.core.splits()
    assert len(examples(datasets['Train']))==11000
    train=tr.sample_train.selected(datasets['Train'])
    assert len(train)==500
    for name,n in [('ctom',300),('daily',300),('inspired',99),('dev',200)]:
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
        if sender=='Qwen3.5-9B':
            model=SimpleNamespace(config=SimpleNamespace(model_type="qwen3_5"),
                                  generation_config=SimpleNamespace(eos_token_id=248044))
            run.direct.configure_stops(model,tok)
            assert {248044,248046} <= set(model.generation_config.eos_token_id)
            assert any(t in model.generation_config.eos_token_id for t in full[len(start):])
        unit=tok.encode('hello',add_special_tokens=False)+[tok.eos_token_id]
        trainer=SimpleNamespace(state=SimpleNamespace(global_step=0),_generate_single_turn=lambda *a:([unit]*8,None))
        rx=SimpleNamespace(speak=lambda *a:[dict(utterance='persuadee: maybe')]*8)
        with patch.object(tr,'self_report',lambda *a:[.2,.8]*4):
            rollout=tr.DialogueRollout(train,rx,tok)
            if sender=='Qwen3.5-9B':
                rollout.stops=model.generation_config.eos_token_id
                alternate=unit[:-1]+[248044, tok.pad_token_id, tok.pad_token_id]
                trainer._generate_single_turn=lambda *a:([unit,alternate]*4,None)
            out=rollout(['0']*8,trainer)
        assert out['trajectory_reward']==[0,1]*4
        assert all(sum(m)==4*len(unit)<len(m)==len(y) for m,y in zip(out['env_mask'],out['completion_ids'],strict=True))
    with patch.dict(os.environ,{'ACCELERATE_USE_CPU':'true'}):
        cfg=tr.config()
    assert cfg.loss_type=='grpo' and cfg.generation_batch_size==cfg.num_generations==8
    print('PASS: splits, senders, 64 search settings, tokenizer boundaries, TRL masks and G8')

if __name__=='__main__':test()
