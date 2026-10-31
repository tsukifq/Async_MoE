import ctypes,json,torch
from pathlib import Path
lib=ctypes.CDLL('/cache/m0-m1-20261005/expert-hook-v6/elapsed_time.so')
lib.elapsed_time_many.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p),ctypes.c_size_t,ctypes.POINTER(ctypes.c_float)];lib.elapsed_time_many.restype=ctypes.c_int
start=torch.cuda.Event(enable_timing=True);events=[torch.cuda.Event(enable_timing=True) for _ in range(43)]
start.record()
for e in events:torch.cuda._sleep(1000);e.record()
torch.cuda.synchronize()
checks=[]
for count in [0,21,43]:
 targets=(ctypes.c_void_p*43)(*[e.cuda_event for e in events]);values=(ctypes.c_float*43)()
 status=lib.elapsed_time_many(start.cuda_event,targets,count,values)
 expected=[start.elapsed_time(e) for e in events[:count]];actual=list(values)[:count]
 assert status==0 and actual==expected,(status,actual,expected)
 checks.append({'count':count,'status':status,'exact_equal':True})
print(json.dumps({'cuda':torch.version.cuda,'checks':checks}))
