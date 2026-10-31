import subprocess
from pathlib import Path
root=Path('/home/o_qinjin/Async_MoE')
base=root/'.runtime-cache/h20/source-waves-20261004'
command=['docker','exec','-e','LOGNAME=o_qinjin','-e','ASYNCEP_TEST_SGLANG_PYTHON=/workspace/third_party/sglang/python','-e','PYTHONPATH=/workspace/third_party/sglang/python:/cache/source-waves-20261004/runtime/deps:/runtime/deps:/cache/agentx-deps','asyncep-agentx-build-20261001','timeout','--kill-after=10s','300s','/cache/venv/bin/python','/workspace/validation/agentx/2026-10-04/source-waves/check_source_waves.py']
for name,args in [('large', ['--groups','2','--slots','1','--tokens','4096','--max-tokens','4096','--skip-reference']),('unpooled',['--groups','6','--slots','0','--scratch-reuse','0','--vary-routing'])]:
    with (base/('check-'+name+'.log')).open('w') as log:
        subprocess.run(command+args+['--output','/cache/source-waves-20261004/check-'+name+'.json'],stdout=log,stderr=subprocess.STDOUT,check=True)
    print('PASS',name,flush=True)
