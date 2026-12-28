from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'baselines'))
import benchmark
from Baseline6_SFT.train import examples
from Baseline7_SFT_GRPO import sample_train
import evaluate
splits=benchmark.core.splits()
assert len(examples(splits['Train']))==19244
assert len(sample_train.selected(splits['Train']))==500
assert evaluate.SPEC['model']!=benchmark.direct.CFG['persuadee']
for name in benchmark.METHODS[:5]:
    print(name,benchmark.sender(name)[0].name)
import importlib
importlib.import_module('Baseline7_SFT_GRPO.train')
print('Seven baseline imports and datasets PASS')
import os
saved=Path.cwd()
sys.path.insert(0,str(root/'evaluation/CSPE'))
import persuader_only as cspe
os.chdir(saved)
assert len(cspe.probes)==200 and len(cspe.valid)==199
assert all(cspe.probes[f'ctom-{i:04}']['goal']==row['goal'] for i,row in enumerate(splits['Eval'][:200],1))
print('CSPE probes PASS')
