import sys,json,math,time,os,statistics as st
from pathlib import Path
import torch
here=Path(__file__).resolve().parent
os.chdir(here)
base=here.parent.parent/'baselines'
sys.path.insert(0,str(base/'Baseline1_Direct'))
import direct as d
read=lambda p:json.loads(Path(p).read_text())
probes=read('probes_200.json')
raw=read(d.CFG['dataset'])[:200]
folders=[]
data=[]
signature=[d.digest(Path('probes_200.json')),d.digest(d.BASE/'roles.json'),d.digest(Path(__file__))]
@torch.inference_mode()
def score_context(prompt, texts):
 # Score all eight continuations in one forward pass with a fixed shape per context.
 prefix = e.encode([prompt], 'persuadee:').input_ids
 ids = e.tok([' '+text for text in texts], add_special_tokens=False)['input_ids']
 width = max(map(len, ids))
 targets = torch.tensor([v+[e.tok.pad_token_id]*(width-len(v)) for v in ids],device='cuda')
 mask = torch.arange(width,device='cuda')[None,:] < torch.tensor(list(map(len, ids)),device='cuda')[:,None]
 seq = torch.cat([prefix.expand(len(ids),-1),targets[:,:-1]],dim=1)
 # Right padding cannot affect earlier target positions in causal attention.
 logits = e.model(input_ids=seq,use_cache=False,logits_to_keep=width).logits
 log_p = -torch.nn.functional.cross_entropy(
  logits.float().flatten(0,1), targets.flatten(),reduction='none').view_as(targets)
 vals = (log_p*mask).sum(1)/mask.sum(1)
 assert torch.isfinite(vals).all()
 return vals.tolist()
