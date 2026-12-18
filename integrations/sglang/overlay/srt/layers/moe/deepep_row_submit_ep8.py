"""Pre-instantiated EP8 FFN graphs with a two-slot drain on the full schedule."""
import ctypes as ct
from pathlib import Path


class SlotLaunch(ct.Structure):
    _fields_ = [("stream", ct.c_void_p), ("graph", ct.c_void_p), ("finished", ct.c_void_p)]


_library = ct.CDLL(str(Path(__file__).with_name("librow_budget_ep8.so")))
_submit = _library.submit_bounded
_submit.argtypes = (
    [ct.POINTER(SlotLaunch), ct.c_uint64, ct.c_uint64, ct.c_uint64]
    + [ct.c_void_p] * 4
    + [ct.c_uint, ct.c_uint]
)
_submit.restype = ct.c_int


class LaunchBundle:
    def __init__(self, contexts, graphs, events, arrivals, seq):
        assert len(contexts) == len(graphs) == len(events) == 8
        self.slots = (SlotLaunch * 8)(*(
            SlotLaunch(c.stream.cuda_stream, g.raw_cuda_graph_exec(), e.cuda_event)
            for c, g, e in zip(contexts, graphs, events)
        ))
        self.arrivals = arrivals.data_ptr()
        self.seq = seq.data_ptr()

    def submit(self, first_gate, initialized, reset, generation_gate, completion, budget=None):
        # Also protect cold or missing-count calls. Before the last source
        # arrives, each expert may retain 63 rows. Final alignment can cost
        # another 63. One slot covers only one set of tails. Two slots cover
        # both sets plus two maximum-size sources. Shorter queues have a
        # separate proof based on the actual global token bound.
        count, eager = (8, 6) if budget is None else budget
        if count == 8 and eager > 6:
            raise ValueError("The full EP8 schedule needs two final drain slots")
        error = _submit(
            self.slots, self.arrivals, self.seq, first_gate,
            initialized.cuda_event, reset.cuda_event,
            generation_gate.cuda_event if generation_gate is not None else None,
            completion.cuda_stream, count, eager,
        )
        if error:
            raise RuntimeError(f"EP8 concurrent graph submission failed with CUresult {error}")
