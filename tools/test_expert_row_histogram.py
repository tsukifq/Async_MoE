#!/usr/bin/env python3
"""GPU validation outside the service; blocking is allowed in this test only."""
import importlib.util,sys,torch,triton
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'benchmarks/hooks/expert_rows/sitecustomize.py'
spec=importlib.util.spec_from_file_location('rows_hook',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);fn=m.make_histogram()
for n in [0,6,17700,24576]:
 ids=torch.randint(-1,256,(n,),device='cuda',dtype=torch.int64);out=torch.empty((256,),device='cuda',dtype=torch.int32)
 fn[(1,)](ids,out,N=n,B=max(256,triton.next_power_of_2(n)),num_warps=8)
 ref=torch.bincount(ids[ids>=0],minlength=256).to(torch.int32)
 assert torch.equal(out,ref)
 print('histogram exact',n,flush=True)
