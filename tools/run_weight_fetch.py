#!/usr/bin/env python3
import argparse,json,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.common.gpu_monitor import GpuMonitor

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--container',default='asyncep-agentx-build-20261001');p.add_argument('--run-id',required=True);a=p.parse_args()
if not all(c.isalnum() or c in '-_' for c in a.run_id):raise ValueError('Unsafe run id')
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
if apps:raise RuntimeError('Weight benchmark requires idle GPUs')
output=a.root/'.runtime-cache/h20'/a.run_id;output.mkdir(parents=True,exist_ok=False)
script=Path(__file__).with_name('bench_weight_fetch.py').resolve().relative_to(a.root.resolve())
command=['docker','exec','-e','USER=codex','-e','GLOO_SOCKET_IFNAME=lo','-e','TORCHINDUCTOR_CACHE_DIR=/cache/'+a.run_id+'/torch-cache',
 '-e','PYTHONPATH=/cache/source-waves-20261004/runtime/deps:/runtime/deps:/cache/agentx-deps',a.container,'/cache/venv/bin/python','-m','torch.distributed.run',
 '--master_addr=127.0.0.1','--master_port=29587','--nproc_per_node=8','/workspace/'+str(script),
 '--output','/cache/'+a.run_id+'/weight-fetch.json','--config','/workspace/benchmarks/configs/deepep-normal-h20.json']
(output/'weight-fetch-command.json').write_text(json.dumps(command,indent=2))
monitor=GpuMonitor(output/'weight-fetch-gpu-monitor.jsonl',container=a.container,interval_s=1).start()
try:
 with (output/'weight-fetch.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
finally:
 (output/'weight-fetch-monitor.json').write_text(json.dumps(monitor.stop(),indent=2))
