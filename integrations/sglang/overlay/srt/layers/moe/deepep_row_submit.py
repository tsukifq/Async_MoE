"""Pre-instantiated EP4/EP8 FFN graphs with a two-slot drain on the full schedule."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path


class SlotLaunch(ct.Structure):
    _fields_ = [("stream", ct.c_void_p), ("graph", ct.c_void_p), ("finished", ct.c_void_p)]


@lru_cache(maxsize=2)
def _submitter(ranks):
    library = ct.CDLL(str(Path(__file__).with_name(f"librow_budget_ep{ranks}.so")))
    submit = library.submit_bounded_v2
    submit.argtypes = (
        [ct.POINTER(SlotLaunch), ct.c_uint64, ct.c_uint64, ct.c_uint64]
        + [ct.c_void_p] * 4
        + [ct.c_uint] * 3
    )
    submit.restype = ct.c_int
    return submit


class LaunchBundle:
    def __init__(self, contexts, graphs, events, arrivals, seq):
        self.ranks = len(graphs)
        if self.ranks not in (4, 8) or not len(contexts) == len(events) == self.ranks:
            raise ValueError("Expected one FFN graph, context and event per rank")
        self.submit_native = _submitter(self.ranks)
        self.slots = (SlotLaunch * self.ranks)(
            *(
                SlotLaunch(c.stream.cuda_stream, g.raw_cuda_graph_exec(), e.cuda_event)
                for c, g, e in zip(contexts, graphs, events)
            )
        )
        self.arrivals = arrivals.data_ptr()
        self.seq = seq.data_ptr()

    def submit(self, first_gate, initialized, reset, generation_gate, completion, budget=None):
        # Also protect cold or missing-count calls. Before the last source
        # arrives, each expert may retain 63 rows. Final alignment can cost
        # another 63. One slot covers only one set of tails. Two slots cover
        # both sets plus two maximum-size sources. Shorter queues have a
        # separate proof based on the actual global token bound.
        count, eager, *extra = (self.ranks, self.ranks - 2) if budget is None else budget
        (second,) = extra or (0,)
        if extra and not (
            self.ranks == 8 and 3 <= count < 8 and eager == 1 and first_gate < second < 8
        ):
            raise ValueError("Invalid second EP8 wait")
        if not 0 <= eager < count <= self.ranks or not 1 <= first_gate <= self.ranks:
            raise ValueError("Invalid FFN launch budget or first gate")
        if count == self.ranks and eager > self.ranks - 2:
            raise ValueError("The full schedule needs two final drain slots")
        error = self.submit_native(
            self.slots,
            self.arrivals,
            self.seq,
            first_gate,
            initialized.cuda_event,
            reset.cuda_event,
            generation_gate.cuda_event if generation_gate is not None else None,
            completion.cuda_stream,
            count,
            eager,
            second,
        )
        if error:
            raise RuntimeError(
                f"EP{self.ranks} concurrent graph submission failed with CUresult {error}"
            )
