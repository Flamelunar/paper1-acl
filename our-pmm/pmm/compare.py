"""Persuader-only CSPE on the common v5 evaluation subset."""
import argparse, statistics, sys
from pathlib import Path
from corpus import ROOT, read, save, sha, freeze, records


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--folder',required=True,type=Path)
    folder=ap.parse_args().folder.resolve()
    expected=[x["scenario"] for x in records("Eval")[:200]]
    rows=read(folder/'full_dialogues.json')[:200]
    sys.path.insert(0,str(ROOT/'evaluation/CSPE'))
    import persuader_only as p
    assert [x['id'] for x in rows]==list(p.probes)
    assert [x['scenario'] for x in rows]==expected and all(len(x['dialogue'])==8 for x in rows)
    valid=set(p.valid)
    if (folder/'valid_summary.json').exists():
        valid.difference_update(read(folder/'valid_summary.json')['excluded_ids'])
    cache=ROOT/'results'/'cspe'
    cache.mkdir(parents=True,exist_ok=True)
    freeze(folder/'cspe_digest.json',dict(dialogue=sha(folder/'full_dialogues.json'),signature=p.SIGNATURE))
    p.full.e=p.d.Engine()
    p.full.e.load(p.d.CFG['persuadee'])
    reference=p.evaluate(cache/p.REFERENCE,rows)
    scores=p.evaluate(folder/p.OUTPUT,rows,reference)
    result=dict(n=len(valid),cspe_x100=100*statistics.mean(scores[k]['cspe'] for k in valid))
    save(folder/'cspe_summary.json',result)
    print(result)


if __name__=='__main__':
    main()
