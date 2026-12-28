import re
import sys
from contextlib import nullcontext

import torch
from peft import PeftModel
from transformers import GenerationConfig
from corpus import BASE, MODEL, CFG
from protocol import labels
from transition import instruction
from planning import Config, select
sys.path.insert(0,str(BASE))
from common import ctom
direct=ctom.direct
SEARCH = Config(mode='tree',depth=3,width=3,discount=.5,min_spread=.05,temperature=1.,plan=True)


PLAN = ('Privately identify the specific unresolved objection and one existing priority. '
        'Choose one new, verifiable way to address the objection or ask a useful clarification. '
        'Respect a refusal. Avoid repeated pitches, invented evidence, incentives and guarantees. '
        'Return a short plan only. Do not draft a reply.')
HINT = ('Offer a concrete, reversible option only if it fits the stated constraints. '
        'Explain how it addresses the concern. Avoid repeating a question, inventing facts, '
        'or treating politeness as agreement. Respect a refusal.')


def batches(items,size):
    for i in range(0,len(items),size):
        yield items[i:i+size]

class Actor:
    def __init__(self,engine,cfg,root_turn=1,world=None):
        self.root_turn=root_turn
        self.engine=engine
        self.cfg=cfg
        self.world=world or engine
        self.ids=labels(self.world.tok)

    def frozen(self):
        m = self.engine.model
        return m.disable_adapter() if isinstance(m, PeftModel) else nullcontext()

    def per_scenario(self,items, fn):
        # Matrix kernels and padding can depend on the other sequences in a batch.
        # The search orders the three siblings contiguously, even at deeper layers.
        if len(items)%self.cfg.width:
            raise ValueError('A branch set must include every sibling')
        result = []
        for group in batches(items,self.cfg.width * self.cfg.wm_scenes):
            values = fn(group)
            if len(values) != len(group):
                raise ValueError("World model returned a misaligned batch")
            result.extend(values)
        return result

    def roots(self, scenarios, histories, turn, seed):
        rows = [dict(scenario=s, dialogue=h) for s,h in zip(scenarios, histories, strict=True)]
        plain = [direct.prompt(r, 'persuader', turn) for r in rows]
        plans = [p.rsplit('Output requirements:',1)[0] + '\n' + PLAN for p in plain]
        with self.frozen():
            # Same prompt, batch order and RNG as Direct on the same history.
            original = self.engine.speak(plain, 'persuader', seed)
            if self.cfg.width==1: return [(x,) for x in original]
            notes = self.engine.complete(plans, seed+500000)
            prompts = [direct.prompt(r, 'persuader', turn, preparation=note.strip() or HINT)
                       for r,note in zip(rows,notes,strict=True)]
            planned = self.engine.speak(prompts, 'persuader', seed+100000)
            if self.cfg.width==2: return list(zip(original,planned,strict=True))
            concrete = self.engine.speak([direct.prompt(r,'persuader',turn,preparation=HINT) for r in rows],
                                         'persuader', seed+200000)
            cols=[original,planned,concrete]
            if self.cfg.width==4:
                extra=[direct.prompt(r,'persuader',turn,preparation=
                        'Offer a different concrete, feasible action than this draft. Respect refusal. Draft: '+a['utterance'])
                       for r,a in zip(rows,concrete,strict=True)]
                cols.append(self.engine.speak(extra,'persuader',seed+300000))
        return list(zip(*cols, strict=True))

    def rank(self,rows,roots,seed):
        import random
        result=[]
        for i,(r,choices) in enumerate(zip(rows,roots,strict=True)):
            order=list(range(len(choices)))
            random.Random(seed+i).shuffle(order)
            prompt='Pick the best message for the goal. Output its zero-based number only. '+str(
                [r['scenario']['background'],r['scenario']['goal'],r['dialogue'],
                 [choices[j]['utterance'] for j in order]])
            info={}
            raw=self.engine.complete([prompt],seed+i,rank_info=info)[0].strip()
            valid=info["finished"] and raw in map(str,range(len(order)))
            j=order[int(raw)] if valid else 0
            trace=dict(selected=j,order=order,rank_output=raw,rank_info=info,
                       branches=[dict(action=x['utterance']) for x in choices])
            if not valid:
                trace["parse_failure"]=dict(reason="invalid index" if info["finished"] else "no EOS",
                                            fallback="Direct", seed=seed+i)
            result.append(dict(**choices[j],trace=trace))
        return result

    def continue_paths(self, items, turn, seed):
        prompts = []
        for s,h,sim in items:
            hint = ('Continue from this hypothetical response only for planning. '
                    'Keep it separate from observed facts.\n'+'\n'.join(sim)+'\n'+HINT)
            prompts.append(direct.prompt(dict(scenario=s, dialogue=h), 'persuader', turn, preparation=hint))
        out = []
        with self.frozen():
            for i, part in enumerate(batches(prompts, CFG['batch_size'])):
                out.extend(self.engine.speak(part, 'persuader', seed+i))
        return out



    @torch.inference_mode()
    def predict(self, items):
        # Only independent sequences share a forward pass. Scoring stays per scene.
        e = self.world
        e.activate(e.path)

        def scores(siblings):
            inp = e.encode([instruction(x) for x in siblings], prefix='State: ')
            z = e.model(**inp, logits_to_keep=1, use_cache=False).logits[:, -1, self.ids].float()
            return (z / self.cfg.temperature).softmax(-1).tolist()

        return self.per_scenario(items, scores)

    @torch.inference_mode()
    def simulate(self, items):
        e = self.world
        e.activate(e.path)
        cfg = GenerationConfig(max_new_tokens=160, do_sample=False,
                               pad_token_id=e.tok.pad_token_id, eos_token_id=e.model.generation_config.eos_token_id)

        def replies(siblings):
            texts = [e.tok.apply_chat_template([dict(role='user', content=instruction(x))],
                     enable_thinking=False,add_generation_prompt=True, tokenize=False) +
                     f'State: {p.index(max(p))}\nReply:' for x, p in siblings]
            inp = e.tok(texts, add_special_tokens=False, padding=True, return_tensors='pt',
                        return_token_type_ids=False).to(e.model.device)
            seq = e.model.generate(**inp, generation_config=cfg)[:, inp.input_ids.size(1):]
            out = []
            for ids, text in zip(seq.tolist(), e.tok.batch_decode(seq, skip_special_tokens=True), strict=True):
                text = re.sub(r'^\s*persuadee:\s*', '', text, flags=re.I)
                text = re.split(r'\b(?:persuader|persuadee|state|reply)\s*:', text, flags=re.I)[0].strip()
                out.append(text if any(v in ids for v in cfg.eos_token_id) else '')
            return out

        return self.per_scenario(items, replies)


class Planner:
    name = 'our-pmm'
    model = CFG['persuader']

    def __init__(self, adapter, cfg, stage='grpo'):
        self.adapter,self.cfg,self.stage=adapter,cfg,stage
        self.world=None

    def reply(self, engine, batch, turn, seed):
        if self.stage=='self' or self.cfg.width==1:
            return select(Actor(engine,self.cfg,turn),batch,turn,seed,self.cfg)
        self.prepare_world(engine)
        return select(Actor(engine,self.cfg,turn,self.world),batch,turn,seed,self.cfg)

    def prepare_world(self,engine):
        if self.world is None:
            from corpus import verify_world
            verify_world()
            self.world=engine if self.model==MODEL else direct.Engine()
            self.world.load(MODEL)
            if self.adapter:
                self.world.model=PeftModel.from_pretrained(self.world.model,str(self.adapter),is_trainable=False).eval()
                self.world.resident[MODEL]=(self.world.model,self.world.tok)
    def release(self):
        self.world=None
