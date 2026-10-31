import json,subprocess,sys
from pathlib import Path
ROOT=Path('/home/o_qinjin/Async_MoE');WORK=ROOT/'.runtime-cache/h20/public-source-waves-20261004'
args=json.loads((WORK/'cohort-plan.json').read_text())['candidate']['args'];tuning=args[args.index('--gemm-num-sms'):]
for arm,rev,name,extra in [('public','f9ac9b24e92abdd429c21e4a93c9d2b3c8db39eb','trace-public-r1',['--deepep-config','benchmarks/configs/deepep-normal-h20.json']),('asyncep','35978746a48bed8252d23f7ce2bc6a1d3cc98b2b','trace-asyncep',tuning)]:
    print('START',name,flush=True)
    with (WORK/(name+'-runner.log')).open('x') as f:
        subprocess.run([sys.executable,str(WORK/'profile_service.py'),'--arm',arm,'--revision',rev,'--name',name,*extra],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    relative='public-source-waves-20261004/'+name
    subprocess.run(['docker','exec','asyncep-agentx-build-20261001','nsys','export','--type','sqlite','--output','/cache/'+relative+'/trace.sqlite','/cache/'+relative+'/nsys.1.nsys-rep'],check=True)
    print('DONE',name,flush=True)
print('PROFILES COMPLETE',flush=True)
