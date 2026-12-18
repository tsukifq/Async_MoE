"""CUDA submission and ownership for one collective prefill buffer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .contract import Batch, Config, invalid_routes, validate_input

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class Completion:
    """The source result is independent of the local destination's last ACK."""

    _output: torch.Tensor
    _event: torch.cuda.Event
    _released: torch.cuda.Event

    def wait(self, *, release=False) -> torch.Tensor:
        """Order the current stream after the result, with no host wait.

        Use release=True before reusing destination-side expert resources.
        """
        import torch

        stream = torch.cuda.current_stream(self._output.device)
        stream.wait_event(self._released if release else self._event)
        self._output.record_stream(stream)
        return self._output

    def query(self, *, release=False) -> bool:
        return (self._released if release else self._event).query()


class Dispatch:
    """Opaque, single-use dispatch. Keep inputs immutable until completion."""

    def __init__(self, ids, state, source_rows):
        self._ids = ids
        self._state = state
        self._source_rows = source_rows
        self._submitted = False


ExpertFn = Callable[[Batch], "torch.Tensor"]


class Buffer:
    """Collectively create one inference-only DeepEP v2 direct buffer.

    All ranks submit one dispatch and one combine per layer, including empty
    sources. A single host thread owns each buffer. Call close collectively.
    """

    def __init__(self, group, config: Config, *, backend="auto", validate=False):
        import deep_ep
        import torch

        if not deep_ep.__version__.startswith("2.6."):
            raise RuntimeError("This adapter requires DeepEP 2.6")
        if backend not in ("auto", "public", "async"):
            raise ValueError("Expected backend auto, public or async")
        self.group = group
        self.config = config
        self._validate = validate
        self._device = torch.device("cuda", torch.cuda.current_device())
        self._index_dtype = deep_ep.topk_idx_t
        self._world = group.size()
        self._rank = group.rank()
        # Cold path only. Catch mismatched config/extension installations
        # before ranks allocate incompatible symmetric memory.
        protocol = getattr(deep_ep._C, "prefill_lanes_version", 0)
        arch = torch.cuda.get_device_capability()[0]
        _, nvlink = deep_ep.get_physical_domain_size(group)
        signature = torch.tensor(
            [
                config.num_max_tokens_per_rank,
                config.hidden,
                config.num_experts,
                config.num_topk,
                config.use_fp8_dispatch,
                config.expert_alignment,
                ("auto", "public", "async").index(backend),
                validate,
                self._index_dtype.itemsize,
                protocol,
                arch,
                nvlink,
            ],
            dtype=torch.int64,
            device=self._device,
        )
        self._require_agreement(signature, "config, ABI or device architecture")
        self._first = self._rank * config.local_experts(self._world)

        self._backend, self.reason = config.backend_for(
            backend, world=self._world, nvlink=nvlink, protocol=protocol, arch=arch
        )
        self._has_lanes = self._backend == "async"
        options = {
            "num_max_tokens_per_rank": config.num_max_tokens_per_rank,
            "hidden": config.hidden,
            "num_topk": config.num_topk,
            "use_fp8_dispatch": config.use_fp8_dispatch,
            "explicitly_destroy": True,
            "allow_hybrid_mode": False,
        }
        if self.backend == "async":
            from deep_ep.buffers.async_ffn import AsyncEPBuffer

            self._ep = AsyncEPBuffer(group, prefill_lanes=True, **options)
            self._reduce = torch.cuda.Stream()
            self._drain = torch.cuda.Stream()
            self._workers = [torch.cuda.Stream() for _ in range(self._world)]
            # The zero-route return path publishes a doorbell and never reads this row.
            self._empty = torch.empty((1, config.hidden), device=self._device, dtype=torch.bfloat16)
        else:
            self._ep = deep_ep.EPBuffer(group, **options)
            self._workers = [torch.cuda.Stream()]
        self._pending = None
        self._last_release = None
        self._poisoned = False

    @property
    def backend(self) -> str:
        return self._backend

    def set_backend(self, backend: str) -> None:
        """Collectively switch between merged and per-source batches.

        Call once at a workload boundary on every rank. Both paths use the
        same symmetric window. The agreement collective also fences all peer
        accesses to that window before its layout changes.
        """
        import torch

        self._check_open()
        if self._pending is not None:
            raise RuntimeError("Cannot switch backends with an outstanding dispatch")
        if backend not in ("public", "async"):
            raise ValueError("Choose 'public' or 'async' at a batch boundary")
        if self._last_release is not None:
            torch.cuda.current_stream().wait_event(self._last_release)
        self._require_agreement(
            torch.tensor([int(backend == "async")], device=self._device),
            "backend choice",
        )
        if backend == "async" and not self._has_lanes:
            raise RuntimeError("This buffer was created without prefill lanes")
        self._backend = backend
        self.reason = "explicit selection at batch boundary"

    def _require_agreement(self, signature, label):
        import torch
        import torch.distributed as dist

        gathered = [torch.empty_like(signature) for _ in range(self._world)]
        dist.all_gather(gathered, signature, group=self.group)
        if (torch.stack(gathered) != signature).any().item():
            raise ValueError(f"Inconsistent {label} across EP ranks")

    def _check_open(self):
        import torch

        if self._ep is None:
            raise RuntimeError("Buffer has been closed")
        if self._poisoned:
            raise RuntimeError("Buffer is unusable after a failed callback")
        if torch.cuda.current_device() != self._device.index:
            raise RuntimeError("Restore the buffer's CUDA device before submission")

    def _any_error(self, error):
        import torch
        import torch.distributed as dist

        flag = torch.as_tensor(error, dtype=torch.int32, device=self._device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.group)
        return bool(flag.item())

    def dispatch(self, x, topk_idx, topk_weights, *, source_tokens=None) -> Dispatch:
        """Submit activations, physical expert IDs and FP32 gate weights.

        Optional source_tokens is the same list of host counts on all ranks.
        Supplying it lets the asynchronous path omit empty callbacks and
        tighten per-lane row bounds without a per-layer count exchange.
        """
        import torch

        self._check_open()
        if self._pending is not None:
            raise RuntimeError("Consume the outstanding dispatch before reusing this buffer")
        cfg = self.config
        error = None
        try:
            validate_input(cfg, x, topk_idx, topk_weights, self._device, self._index_dtype)
            source_rows = cfg.source_rows(source_tokens, self._world, self._rank, topk_idx.size(0))
        except ValueError as exc:
            if not self._validate:
                raise
            error = exc
        if self._validate and self._any_error(
            True if error else invalid_routes(topk_idx, topk_weights, cfg.num_experts)
        ):
            raise error or ValueError("Invalid inputs, expert IDs or weights on an EP rank")
        if self._validate:
            counts = [-1] * self._world if source_tokens is None else source_tokens
            self._require_agreement(torch.tensor(counts, device=self._device), "source_tokens")
        if self.backend == "async":
            lanes = self._ep.lanes
            transport, event = lanes.dispatch_prefill(
                x,
                topk_idx,
                topk_weights,
                cfg.num_experts,
                cfg.expert_alignment,
                0,
                False,
                None,
            )
            state = (transport, event, lanes.get_streaming_lane_view())
        else:
            state = self._ep.dispatch(
                x,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                num_experts=cfg.num_experts,
                expert_alignment=cfg.expert_alignment,
                do_expand=True,
                do_cpu_sync=False,
                previous_event=self._ep.capture(),
                async_with_compute_stream=True,
                allocate_on_comm_stream=True,
            )
        self._pending = Dispatch(topk_idx, state, source_rows)
        return self._pending

    def combine(
        self,
        handle: Dispatch,
        experts: ExpertFn,
        *,
        experts_ready: torch.cuda.Event | None = None,
    ) -> Completion:
        """Run local experts as inputs become ready and queue weighted BF16 returns.

        The callback enqueues work on the current CUDA stream. It must return
        one contiguous, already weighted BF16 row per row of the input capacity.
        By default workers depend on the caller stream. Supply a previously
        recorded event if all expert resources were ready before local attention.
        """
        import torch

        self._check_open()
        if self._pending is None or handle is not self._pending or handle._submitted:
            raise ValueError("Expected the outstanding dispatch from this buffer")
        if not callable(experts):
            raise TypeError("Expected a callable expert function")
        if experts_ready is None:
            experts_ready = torch.cuda.current_stream().record_event()
        elif (
            not isinstance(experts_ready, torch.cuda.Event) or experts_ready.device != self._device
        ):
            raise ValueError("Expected an event recorded on this buffer's device")
        return self._finish(handle, experts, experts_ready)

    def _finish(self, handle, experts, experts_ready, failure=None):
        import torch

        def run(batch):
            nonlocal failure
            if failure is None:
                try:
                    out = experts(batch)
                    if (
                        not isinstance(out, torch.Tensor)
                        or out.dtype != torch.bfloat16
                        or out.device != self._device
                        or out.shape != batch.x.shape
                        or not out.is_contiguous()
                    ):
                        raise ValueError("Expected contiguous weighted BF16 rows matching Batch.x")
                    return out
                except Exception as exc:  # noqa: BLE001 - finish the protocol before re-raising
                    failure = exc
            # Finish the submitted protocol even if a Python callback failed.
            # The failing step is invalid on all ranks and must be discarded.
            return torch.zeros_like(batch.x, dtype=torch.bfloat16)

        handle._submitted = True
        if self.backend == "async":
            result = self._combine_lanes(handle, run, experts_ready)
        else:
            result = self._combine_public(handle, run, experts_ready)
        self._pending = None
        self._last_release = result._released
        handle._state = handle._ids = None
        peer_error = self._validate and self._any_error(failure is not None)
        if failure is not None or peer_error:
            self._poisoned = True
            raise failure or RuntimeError("The expert callback failed on another rank")
        return result

    def _combine_public(self, handle, run, experts_ready):
        import torch

        recv, _, weights, context, event = handle._state
        x, scales = recv if isinstance(recv, tuple) else (recv, None)
        ends = context.psum_num_recv_tokens_per_expert
        worker = self._workers[0]
        worker.wait_event(experts_ready)
        with torch.cuda.stream(worker):
            event.current_stream_wait()
            for tensor in (x, scales, weights, ends):
                if tensor is not None:
                    tensor.record_stream(worker)
            rows = run(
                Batch(
                    x,
                    scales,
                    weights,
                    ends,
                    self._first,
                    None,
                    self.config.expert_alignment,
                )
            )
            out, _, done = self._ep.combine(
                rows,
                context,
                previous_event=self._ep.capture(),
                async_with_compute_stream=True,
                allocate_on_comm_stream=True,
            )
            done.current_stream_wait()
            complete = worker.record_event()
            return Completion(out, complete, complete)

    def _combine_lanes(self, handle, run, experts_ready):
        import torch

        _, transport_done, view = handle._state
        x, scales, weights, metadata, ends, _, generation = view
        lanes = self._ep.lanes
        capacity = self.config.num_max_tokens_per_rank
        # This fence covers e.g. caller-prepared expert weights. Each source
        # waits only on its own pack publication after that.
        for source, worker in enumerate(self._workers):
            with torch.cuda.stream(worker):
                worker.wait_event(experts_ready)
                lanes.runtime.wait_prefill_lane(source, generation)
                limit = x.size(1) if handle._source_rows is None else handle._source_rows[source]
                rows = self._empty
                if limit:
                    rows = run(
                        Batch(
                            x[source, :limit],
                            None if scales is None else scales[source, :limit],
                            weights[source, :limit],
                            ends[source],
                            self._first,
                            source,
                            self.config.expert_alignment,
                        )
                    )
                src = metadata.narrow(0, source * capacity, capacity)
                lanes.streaming_combine_return(rows, src, source, generation)
                lanes.release_streaming_lane(source, generation)
        with torch.cuda.stream(self._reduce):
            lanes.runtime.wait_prefill_returns(generation)
            out, ready = lanes.streaming_combine_reduce(handle._ids, generation)
            complete = self._reduce.record_event()
        # The source may consume its result while another source still needs
        # this destination. Only the lifetime stream joins *all* local returns.
        with torch.cuda.stream(self._drain):
            ready.current_stream_wait()
            transport_done.current_stream_wait()
            lanes.release_streaming_lane_view()
            released = self._drain.record_event()
        return Completion(out, complete, released)

    def close(self):
        """Collectively release resources once all dispatches have been consumed."""
        if self._pending is not None:
            raise RuntimeError("Call combine before closing a buffer with an open dispatch")
        if self._ep is not None:
            self._ep.destroy()
            self._ep = None

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        import torch

        pending = self._pending
        if pending is None:
            self.close()
            return
        if pending._submitted:
            # Native submission failed mid-protocol. Replaying a return could
            # overwrite an outstanding generation. Let the launcher abort.
            return
        # On premature context exit, complete the outstanding protocol with
        # the same error path as a failed expert callback, then close. Keep
        # the original exception if the caller was unwinding.
        missing = RuntimeError("Leaving Buffer with an unconsumed dispatch")
        try:
            self._finish(pending, None, torch.cuda.current_stream().record_event(), missing)
        except RuntimeError as error:
            if error is not missing:
                raise
        self.close()
        if exc_type is None:
            raise missing
