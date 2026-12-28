"""Resolve frozen IDs. Never expose the original dialogue or acceptance labels."""
import csv, hashlib, json, os, zipfile
from pathlib import Path
from corpus import ROOT, records

INDEX=ROOT/'exp-plan/test-index.csv'
RAW=Path(os.getenv('PMM_RAW','/home/user/Data/raw'))
SETS={'ctom':('CToMPersu',525),'daily':('DailyPersuasion',525),'inspired':('INSPIRED',99)}

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def tsv(name):
    with (RAW/'INSPIRED/data'/name).open() as f:
        yield from csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE)

def cases(key):
    if key=='dev':
        ordered=sorted(enumerate(records('Dev',True)),key=lambda it:digest(f'101:{it[0]}'))
        seen=set()
        for i,row in ordered:
            bg=' '.join(row['scenario']['background'].lower().split())
            lines=row['dialog']
            if bg in seen or len(lines) not in (6,8) or not all(
                s.strip().startswith(('persuader:','persuadee:')[j%2]) for j,s in enumerate(lines)):
                continue
            seen.add(bg)
            yield f'dev-{i:04}',row['scenario']
            if len(seen)==200:return
        raise ValueError('Incomplete Dev selection')
    dataset,n=SETS[key]
    with INDEX.open() as f:
        rows=[r for r in csv.DictReader(f) if r['dataset']==dataset]
    if len(rows)!=n or len({r['case_id'] for r in rows})!=n:raise ValueError(dataset)
    if key!='ctom' and 'PMM_RAW' not in os.environ:
        src=ROOT/'data'/dataset/'test.jsonl'
        expected=(src.parent/'SHA256SUMS').read_text().split()[0]
        if hashlib.sha256(src.read_bytes()).hexdigest()!=expected:raise ValueError(src)
        batch=[json.loads(line) for line in src.read_text().splitlines()]
        for x,r in zip(batch,rows,strict=True):
            s=x['scenario']
            if x['id']!=r['case_id'] or set(s)!={'background','goal','persuader','persuadee','domain'}:
                raise ValueError(r)
            if key=='daily' and digest(' '.join(s['background'].lower().split()))!=r['cluster_key']:
                raise ValueError(r)
            yield x['id'],dict(s,preventive={},generative={})
        return
    if key=='ctom': raw=records('Eval')
    if key=='daily':
        with zipfile.ZipFile(RAW/'DailyPersuasion/DailyPersuasion_full_version.zip') as z:
            with z.open('DailyPersuasion_full_version.json') as f:raw=json.load(f)
    if key=='inspired':
        mapping={r['dialog_id']:r['movie_id'] for r in tsv('dialog_data/test.tsv')}
        movies={(r['video_id'],r['title'],r['year']):r for r in tsv('movie_database.tsv')}
    for r in rows:
        if key=='inspired':
            vid=mapping[r['source_id']]
            if vid!=r['cluster_key']:raise ValueError(r)
            m=movies[vid,r['title'],r['year']]
            title=m['title']+' ('+m['year']+')'
            s=dict(persuader='Recommender',persuadee='Seeker',domain=['Film'],
                   background=f"A recommender is talking with a movie seeker. Preferences unknown. Film: {title}. {m['genre']}. {m['short_plot']}",
                   goal=f'Persuade the seeker to watch the trailer for {title}.')
        else:
            src=raw[int(r['source_index_0based'])]
            s=dict(src['scenario'])
            if digest(' '.join(s['background'].lower().split()))!=r['cluster_key']:raise ValueError(r)
            if key=='daily':
                if src['id']!=r['source_id']:raise ValueError(r)
                s['domain']=sorted({v for d in s['domain'] for v in d['domain']})
        for k in ('preventive','generative'):s.setdefault(k,{})
        yield r['case_id'],s
