"""Single-GPU evaluation for all seven senders. Never overwrites the published table."""
import argparse
import json
from pathlib import Path
import run_prompts
import run_v4
from common import ctom, direct_training as training
from common.ctom import direct
from Baseline4_Strategic import train as core

METHODS = ['direct','cot','tomap','strategic','ma2p','sft','grpo']


def sender(name):
    if name in METHODS[:5]:
        return run_v4.load_v4_method(name)[0], None
    directory = ('Baseline6_SFT/lora' if name=='sft' else
                 'Baseline7_SFT_GRPO/int8-group-4-seed101-n500-continuous')
    base=ctom.ROOT/'weights'/directory
    spec=json.loads((base/'manifest.json').read_text())
    last=training.checkpoints(base)[-1]
    expected=2406 if name=='sft' else 500
    if spec['method']!=name or spec['total_steps']!=expected or last.name!=f'step-{expected:06}':
        raise ValueError('Complete training first')
    return training.AdapterDirect(last,name),direct.digest(last/'adapter_model.safetensors')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=METHODS)
    parser.add_argument('--count',type=int,choices=[200,525],default=200)
    args=parser.parse_args()
    method,adapter=sender(args.method)
    data=core.splits()['Eval'][:args.count]
    folder=ctom.ROOT/'results'/f'{args.method}_{args.count}'
    with core.gpu_lock():
        folder.mkdir(exist_ok=True,parents=True)
        sources=[p for p in (ctom.ROOT/'baselines').rglob('*') if p.suffix in ('.py','.txt','.json') and 'exp_data' not in p.parts]
        ctom.freeze(folder/'manifest.json',dict(method=args.method,n=args.count,seed=101,adapter=adapter,
                    config=direct.CFG,files={str(p.relative_to(ctom.ROOT)):direct.digest(p) for p in sources}))
        run_prompts.generate(method,folder,data,101)
        ctom.torch.cuda.empty_cache()
        ctom.evaluate_run(method,folder,data,smoke=True)
        print(run_v4.report_scores(folder))


if __name__=='__main__':
    main()
