"""Fixed 200-case protocol with separate output for replays."""
import argparse
from dataclasses import asdict
import torch
from actor import ctom, Planner, SEARCH
from fit import adapter, code, root, STAGES
from corpus import freeze, records, sha, RUNS
from data import SEED, check
from transition import PROMPT_ID, EVIDENCE


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=STAGES)
    ap.add_argument('--run',help='load a freshly trained experiment instead of published weights')
    ap.add_argument('--count',type=int,choices=[200,525],default=200)
    args=ap.parse_args()
    path=adapter(args.stage,root(args.run))
    rows=[x['scenario'] for x in records('Eval')[:args.count]]
    folder=root(args.run)/'replay'/f'{args.stage}_{args.count}'
    check(len(rows)==args.count and folder.resolve()==folder, 'invalid replay')
    freeze(folder/'manifest.json',dict(search=asdict(SEARCH),seed=SEED,split='Eval',n=len(rows),
           adapter=sha(path/'adapter_model.safetensors'),forecast=PROMPT_ID,
           instruction=EVIDENCE,code=code()))
    planner=Planner(path,SEARCH)
    ctom.generate_dialogues(planner,folder,rows,SEED)
    torch.cuda.empty_cache()
    ctom.evaluate_run(planner,folder,rows,smoke=True)
    print(folder,(folder/'summary.json').read_text())


if __name__=='__main__':
    main()
