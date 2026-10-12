import os,subprocess,tarfile
from pathlib import Path
base=Path('/app/hzj/liujianjian/ljj-1-paper/acceleration_validation')
with tarfile.open(base/'causal_conv1d-1.5.2.tar.gz') as t:t.extractall(base,filter='data')
source=base/'causal_conv1d-1.5.2';p=source/'setup.py';s=p.read_text();(source/'setup.py.original').write_text(s)
a=s.index('        cc_flag.append("-gencode")');b=s.index('\n    # HACK:',a)
s=s[:a]+'        # Local build restricted to this server\'s A100 (SM80).\n        cc_flag.extend(["-gencode", "arch=compute_80,code=sm_80"])\n'+s[b:];p.write_text(s)
(base/'local_wheels').mkdir(exist_ok=True)
env={**os.environ,'CUDA_HOME':'/usr/local/cuda-11.8','MAX_JOBS':'2','CAUSAL_CONV1D_FORCE_BUILD':'TRUE','PYTHONPATH':str(base/'packages'),'TMPDIR':str(base/'tmp'),'PATH':str(base/'packages/bin')+':/usr/local/cuda-11.8/bin:'+os.environ['PATH']}
subprocess.run(['/app/hzj/anaconda3/envs/ljj/bin/python','-m','pip','wheel','--no-index','--no-deps','--no-build-isolation','--wheel-dir',str(base/'local_wheels'),str(source)],env=env,check=True)
print('Local SM80 wheel build complete',flush=True)
