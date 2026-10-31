import json,subprocess,sys
from pathlib import Path
ROOT=Path('/home/o_qinjin/Async_MoE');WORK=ROOT/'.runtime-cache/h20/public-source-waves-20261004'
args=json.loads((WORK/'cohort-plan.json').read_text())['candidate']['args'];tuning=args[args.index('--gemm-num-sms'):]
with (WORK/'trace-asyncep-runner-r1.log').open('x') as f:
    subprocess.run([sys.executable,str(WORK/'profile_service.py'),'--arm','asyncep','--revision','35978746a48bed8252d23f7ce2bc6a1d3cc98b2b','--name','trace-asyncep',*tuning],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
relative='public-source-waves-20261004/trace-asyncep'
with (WORK/'export-asyncep.log').open('x') as f:
    subprocess.run(['docker','exec','asyncep-agentx-build-20261001','nsys','export','--type','sqlite','--output','/cache/'+relative+'/trace.sqlite','/cache/'+relative+'/nsys.1.nsys-rep'],stdout=f,stderr=subprocess.STDOUT,check=True)
print('ASYNCEP PROFILE COMPLETE',flush=True)
