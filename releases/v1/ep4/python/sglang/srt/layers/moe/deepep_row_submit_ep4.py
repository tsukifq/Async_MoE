"""Submit four pre-instantiated, independently owned FFN slot graphs."""
import ctypes as ct
import os
from pathlib import Path


class SlotLaunch(ct.Structure):
    _fields_=[("stream",ct.c_void_p),("graph",ct.c_void_p),("finished",ct.c_void_p)]


_library=ct.CDLL(str(Path(__file__).with_name("librow_submit_ep4.so")))

def submit_function():
    mode = os.getenv("ASYNCEP_FFN_COALESCE_SYNC", "0")
    if mode not in ("0", "1"):
        raise ValueError("ASYNCEP_FFN_COALESCE_SYNC must be 0 or 1")
    func = _library.submit_slots_coalesced if mode == "1" else _library.submit_slots
    func.argtypes = [ct.POINTER(SlotLaunch), ct.c_uint64, ct.c_uint64, ct.c_uint64] + [ct.c_void_p] * 4
    func.restype = ct.c_int
    return func


class LaunchBundle:
    def __init__(self,contexts,graphs,events,arrivals,seq):
        assert len(contexts)==len(graphs)==len(events)==4
        self.slots=(SlotLaunch*4)(*(SlotLaunch(c.stream.cuda_stream,g.raw_cuda_graph_exec(),e.cuda_event)
                                   for c,g,e in zip(contexts,graphs,events)))
        self.arrivals=arrivals.data_ptr()
        self.seq=seq.data_ptr()
        self._submit = submit_function()

    def submit(self,first_gate,initialized,reset,generation_gate,completion):
        error=self._submit(self.slots,self.arrivals,self.seq,first_gate,initialized.cuda_event,
                      reset.cuda_event,generation_gate.cuda_event if generation_gate is not None else None,
                      completion.cuda_stream)
        if error:
            raise RuntimeError(f"EP4 concurrent graph submission failed with CUresult {error}")

def managed_storage(size,device):
    import weakref
    import torch

    lib=_library
    lib.reserve_managed_ffn.argtypes=[ct.c_size_t,ct.POINTER(ct.c_uint64)]
    lib.reserve_managed_ffn.restype=ct.c_int
    lib.release_managed_ffn.argtypes=[ct.c_uint64]
    lib.release_managed_ffn.restype=ct.c_int

    class ManagedBytes:
        pass

    ptr=ct.c_uint64()
    with torch.cuda.device(device):
        error=lib.reserve_managed_ffn(size,ct.byref(ptr))
        if error:
            raise RuntimeError(f"cuMemAllocManaged FFN storage returned {error}")
        owner=ManagedBytes()
        release=weakref.finalize(owner,lib.release_managed_ffn,ptr.value)
        release.atexit=False
        owner.__cuda_array_interface__=dict(version=3,shape=(size,),typestr="|u1",
                                            data=(ptr.value,False))
        tensor=torch.as_tensor(owner,device=device)
        if tensor.data_ptr()!=ptr.value or tensor.nbytes!=size:
            raise RuntimeError("managed storage was copied during import")
        return tensor,owner
