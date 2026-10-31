import json
from pathlib import Path
import subprocess
import sys
ROOT=Path('/home/o_qinjin/Async_MoE')
WORK=ROOT/'.runtime-cache/h20/public-source-waves-20261004'
def call(args,name):
    print('START',name,flush=True)
    with (WORK/(name+'.log')).open('x') as f:
        subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('DONE',name,flush=True)
for kind,repeats in [('cohort',5),('cold',2)]:
    call(['tools/run_paired_restarts.py','--plan',WORK/(kind+'-plan.json'),'--repeats',repeats,'--run'],kind)
public_rev=subprocess.check_output(['git','-C',str(ROOT/'.runtime-cache/agentx/public-sglang'),'rev-parse','HEAD'],text=True).strip()
candidate=json.loads((WORK/'cohort-plan.json').read_text())['candidate']['args']
tuning=candidate[candidate.index('--gemm-num-sms'):]
for arm,rev,extra in [('public',public_rev,['--deepep-config','benchmarks/configs/deepep-normal-h20.json']),('asyncep','35978746a48bed8252d23f7ce2bc6a1d3cc98b2b',tuning)]:
    call([WORK/'profile_service.py','--arm',arm,'--revision',rev,'--name','trace-'+arm,*extra],'profile-'+arm)
    relative='public-source-waves-20261004/trace-'+arm
    subprocess.run(['docker','exec','asyncep-agentx-build-20261001','nsys','export','--type','sqlite','--output','/cache/'+relative+'/trace.sqlite','/cache/'+relative+'/nsys.1.nsys-rep'],check=True)
print('SUITE COMPLETE',flush=True)
