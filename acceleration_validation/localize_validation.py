import os,json,signal,zipfile,stat,time
from pathlib import Path
base=Path('/app/hzj/liujianjian/ljj-1-paper/acceleration_validation');local=Path('/tmp/aaai_acceleration_20261007');local.mkdir(exist_ok=True)
procs={}
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  args=[s.decode(errors='replace') for s in (p/'cmdline').read_bytes().split(b'\0') if s]
  status=(p/'status').read_text();ppid=int(next(l.split()[1] for l in status.splitlines() if l.startswith('PPid:')))
  procs[int(p.name)]=(ppid,args)
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
roots={pid for pid,(ppid,args) in procs.items() if len(args)>2 and args[1]=='-u' and (args[2]==str(base/'benchmark_qwen35.py') or args[2]==str(base/'build_conv_remote.py'))}
stop=set(roots)
while True:
 new={pid for pid,(ppid,args) in procs.items() if ppid in stop}-stop
 if not new:break
 stop.update(new)
for pid in sorted(stop-roots,reverse=True)+sorted(roots):
 try:os.kill(pid,signal.SIGTERM)
 except ProcessLookupError:pass
print('Stopped validation processes only',sorted(stop))
packages=local/'packages';packages.mkdir(exist_ok=True)
for name in ['flash_linear_attention-0.3.2-py3-none-any.whl','fla_core-0.3.2-py3-none-any.whl','einops-0.8.1-py3-none-any.whl','ninja-1.13.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl']:
 with zipfile.ZipFile(base/name) as z:
  z.extractall(packages)
  for info in z.infolist():
   mode=info.external_attr>>16
   if mode&0o111 and not info.is_dir():os.chmod(packages/info.filename,mode&0o777)
for name in ['cache','tmp','wheels']:(local/name).mkdir(exist_ok=True)
print('Validation packages extracted to local disk',packages)
