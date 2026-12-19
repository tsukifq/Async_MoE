"""EP8 prefill replica manager. Called once per model forward, including idle ranks."""

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .adaptive_confirm import ConfirmedWindow
from .adaptive_exchange import WEIGHTS, Staging, set_tables
from .adaptive_policy import E, L, R, validate

logger = logging.getLogger(__name__)


class AdaptiveController:
    """Fixed primaries and one or two foreign slots per rank. All eight ranks step together."""

    def __init__(self, table, model, meta, rank, group):
        self.rank = rank
        self.gpu = group.device_group
        self.cpu = group.cpu_group
        if not all(
            dist.get_rank(g) == rank and dist.get_world_size(g) == R
            for g in [self.gpu, self.cpu, None]
        ):
            raise RuntimeError("Adaptive placement needs one 8-rank world in physical rank order")
        self.table = table
        self.meta = meta
        self.layout = (
            meta.physical_to_logical_map_cpu.numpy().reshape(L, R, -1).astype(np.int64, copy=True)
        )
        validate(self.layout)
        self.seq = self.generation = 0
        self.w = 4
        self.budget = 32
        self.cap = 4
        self.audit = os.getenv("ASYNC_MOE_AUDIT") == "1"
        self.args = {
            "budget": self.budget,
            "adaptive_budget": os.getenv("ASYNC_MOE_ADAPTIVE_BUDGET") == "1",
            "per_rank": self.cap,
            "adaptive": True,
            "both": os.getenv("ASYNC_MOE_BOTH", "1") == "1",
            "ema": 0.5,
            "margin": 1.0,
        }
        self.policy = ConfirmedWindow(self.layout, **self.args)
        self.counter = torch.zeros((L, E), device="cuda", dtype=torch.int32)
        self.table.counters = self.counter.unbind()
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="ep8-plan") if not rank else None
        self.cpu_counts = (
            torch.empty((L, E), dtype=torch.int32, pin_memory=True) if not rank else None
        )
        self.packet = torch.empty((2 * self.budget + 1, 5), dtype=torch.int32, device="cpu")
        self.future = None
        self.ready = torch.cuda.Event()
        self.samples = []
        self.logfile = None
        if not rank and os.getenv("ASYNC_MOE_PLAN_LOG"):
            self.logfile = Path(os.environ["ASYNC_MOE_PLAN_LOG"]) / "plan.jsonl"
        weights = {
            m.layer_id: tuple(getattr(m, k) for k in WEIGHTS)
            for m in model.modules()
            if hasattr(m, "_v2_replica_loads")
        }
        self.exchange = Staging(
            weights,
            rank,
            self.gpu,
            self.cap,
            audit_group=self.cpu,
            audit=self.audit,
            peer_staging=os.getenv("ASYNC_MOE_PEER_STAGING") == "1",
        )
        self.moves = []
        self.follow = []
        set_tables(meta, table.alt_matrix, self.layout, self.audit)
        start = time.perf_counter()
        self.exchange.warmup(meta, table.alt_matrix, self.layout)
        self.note(
            "loaded",
            period=self.w,
            policy=self.args,
            width=self.exchange.width,
            peer_staging=self.exchange.peer is not None,
            staging_bytes=self.exchange.rx.nbytes * (1 if self.exchange.peer is not None else 2),
            warm_ms=(time.perf_counter() - start) * 1000,
            min_tokens=self.policy.min_tokens,
            sizes=self.exchange.sizes,
            shapes=[list(t.shape) for t in weights[0]],
            types=[str(t.dtype) for t in weights[0]],
            audit=self.audit,
        )
        logger.info(
            "EP8 incremental placement rank=%s period=%s capacity=%s payload_bytes=%s",
            rank,
            self.w,
            self.cap,
            self.exchange.width,
        )

    def note(self, kind, **kwargs):
        if self.logfile:
            with self.logfile.open("a") as f:
                f.write(
                    json.dumps(
                        dict(
                            kind=kind,
                            step=self.seq,
                            generation=self.generation,
                            clock=time.time(),
                            **kwargs,
                        )
                    )
                    + "\n"
                )

    def _plan(self):
        self.ready.synchronize()
        start = time.perf_counter()
        counts = self.cpu_counts.numpy()
        first, second, extra = self.policy.plan(self.layout, counts)
        if self.audit and not (counts.sum(1) == counts[0].sum()).all():
            raise RuntimeError("Inconsistent per-layer count")
        extra.update(rows=int(counts.sum()), layers=int((counts.sum(1) > 0).sum()))
        return first, second, dict(extra, ms=1000 * (time.perf_counter() - start))

    def _begin(self):
        if self.moves or self.future is not None or self.follow:
            raise RuntimeError("Unfinished online plan")
        dist.reduce(self.counter, 0, group=self.gpu, async_op=True).wait()
        if not self.rank:
            self.cpu_counts.copy_(self.counter, non_blocking=True)
            self.ready.record()
            self.future = self.pool.submit(self._plan)
        self.counter.zero_()

    def _announce(self):
        info = {}
        if not self.rank:
            first, second, info = self.future.result()
            self.future = None
            self.packet.zero_()
            self.packet[0, :4] = torch.tensor(
                [self.seq, self.generation, len(first), len(second)], dtype=torch.int32
            )
            if first:
                self.packet[1 : 1 + len(first) + len(second)] = torch.tensor(
                    first + second, dtype=torch.int32
                )
        dist.broadcast(self.packet, 0, group=self.cpu)
        seq, generation, n, m = self.packet[0, :4].tolist()
        if (
            (seq, generation) != (self.seq, self.generation)
            or not (0 <= m <= self.budget and 0 <= n <= self.budget)
            or (m and not n)
        ):
            raise RuntimeError("Replica generation diverged")
        self.moves = self.packet[1 : 1 + n].tolist()
        self.follow = self.packet[1 + n : 1 + n + m].tolist()
        return info

    def _stage(self, first):
        start = time.perf_counter()
        if first:
            info = self._announce()
        else:
            self.moves, self.follow = self.follow, []
            info = {"ms": 0.0, "follow": True}
        control_ms = (time.perf_counter() - start) * 1000
        size = self.exchange.stage(self.layout, self.moves) if self.moves else 0
        if not self.rank:
            self.note(
                "decision",
                **info,
                control_ms=control_ms,
                changes=self.moves,
                bytes=size,
                enqueue_ms=1000 * (time.perf_counter() - start),
            )

    def _commit(self):
        start = time.perf_counter()
        readers = list(self.table.readers.values())
        if not readers:
            raise RuntimeError("Missing FFN retirement state")
        self.layout = self.exchange.publish(self.meta, self.table.alt_matrix, readers=readers)
        self.generation += 1
        if self.logfile:
            self.samples.append((self.generation, self.exchange.times))
        self.note(
            "published",
            publish_ms=1000 * (time.perf_counter() - start),
            n=len(self.moves),
        )
        self.moves = []

    @torch.no_grad()
    def step(self):
        self.seq += 1
        phase = self.seq % self.w
        while self.samples and self.samples[0][1][3].query():
            gen, (a, b, c, d) = self.samples.pop(0)
            self.note(
                "durations",
                measured_generation=gen,
                transfer_ms=a.elapsed_time(b),
                commit_ms=c.elapsed_time(d),
            )
        # Phase 0 retires a possible second transfer before taking the next
        # snapshot. In-flight steps always see one complete mapping.
        if self.moves:
            self._commit()
        if phase == 0:
            self._begin()
        elif phase == 1 and self.seq > self.w:
            self._stage(True)
        elif phase == 3 and self.follow:
            self._stage(False)
