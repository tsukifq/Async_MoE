"""CPU-only causal, multi-layer DP+EP discrete-event model.

No CUDA/runtime imports. Times are milliseconds, bandwidth bytes/ms. Measured
durations are inputs; measured output timestamps are exclusively validation labels.
Attention service occupies one indivisible GPU task. The old kernel-interleaved
rule is retained solely for before/after diagnostics. GEMM is never preempted.
Weight copies pause during owner communication.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import heapq
import math
import statistics

import numpy as np

EXPERT_BYTES = 24 * 2**20 + 6144
RESULT_BYTES = 4096 * 2
TOKEN_BYTES = 4096 + 32 * 4


def describe(values):
    a = np.asarray(list(values), dtype=float)
    return {"n": len(a), **({"mean": float(a.mean()), "p50": float(np.median(a)),
                            "p90": float(np.quantile(a, .9)), "max": float(a.max())} if len(a) else {})}


@dataclass
class GemmCurve:
    w13: list[tuple[float, float]]
    w2: list[tuple[float, float]]

    @classmethod
    def from_measurements(cls, records):
        curves = {}
        for name in ("w13", "w2"):
            points = defaultdict(list)
            for r in records:
                if r["timing"] != "gpu_only" or r["gemm"] != name:
                    continue
                m = r["rows_per_expert"]
                for split in (1, 2, 4, 8):
                    key = "single_us" if split == 1 else f"split{split}_us"
                    # These are 32-expert batches, not single-expert measurements.
                    points[m / split].append(r[key] / split / 1000 / 32)
            # Choose the unsplit observation where available, pooled split samples
            # only below 192 rows. A monotone floor avoids inverse small-M costs.
            unsplit = {r["rows_per_expert"]: r["single_us"] / 1000 / 32 for r in records
                       if r["timing"] == "gpu_only" and r["gemm"] == name}
            out, floor = [], 0.
            for m in sorted(points):
                floor = max(floor, unsplit.get(m, statistics.median(points[m])))
                out.append((m, floor))
            curves[name] = out
        if any(len(v) < 2 for v in curves.values()):
            raise ValueError("Both W13 and W2 require at least two curve points")
        return cls(**curves)

    @staticmethod
    def interpolate(points, rows):
        rows = np.asarray(rows, dtype=float)
        x, y = map(np.asarray, zip(*points))
        out = np.interp(rows, x, y)
        out = np.where(rows > x[-1], y[-1] + (rows-x[-1])*(y[-1]-y[-2])/(x[-1]-x[-2]), out)
        return np.where(rows > 0, out, 0.)

    def cost(self, rows):
        return float((self.interpolate(self.w13, rows) + self.interpolate(self.w2, rows)).sum())

    def stages(self, rows):
        return float(self.interpolate(self.w13, rows).sum()), float(self.interpolate(self.w2, rows).sum())


@dataclass
class Frame:
    case: str
    forward: int
    layer_types: list[str]
    rows: np.ndarray                 # [layer, source, global expert]
    attention: np.ndarray            # [layer, source] compute duration
    initial: np.ndarray              # [source] relative first-attention starts
    gap: np.ndarray                  # [layer, source] previous output -> attention
    publish: np.ndarray              # [layer, source] attention -> publish duration
    copy: np.ndarray                 # [layer, owner, source] publish -> arrival
    returns: np.ndarray              # [layer, owner, source] scatter -> return
    reduce: np.ndarray               # [layer, source] last owner return -> output
    scale: np.ndarray                # [layer, owner] curve normalization
    prediction: np.ndarray           # [source], frozen host-feature costs
    actual_source: int
    measured_duration: float | None = None
    measured_critical: np.ndarray | None = None
    measured_attention_ends: np.ndarray | None = None
    yield_window: np.ndarray | None = None
    launch: np.ndarray | None = None # [layer, owner, fixed pair] submission duration
    empty_cost: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)
    attention_service: list | None = None
    dispatch: np.ndarray | None = None

    @property
    def n(self):
        return self.rows.shape[1]

    @property
    def layers(self):
        return self.rows.shape[0]


@dataclass(frozen=True)
class Parameters:
    group_overhead_ms: float = .3
    helper_gemm_multiplier: float = 1.
    fetch_bandwidth: float = 346.045 * 1e6
    inbound_bandwidth: float = 381.18 * 1e6
    overlap_bandwidth: float = 193.04 * 1e6
    communication_multiplier: float = 1.8448
    overlap_fetch: bool = False
    pessimistic_duplicates: bool = False
    direct_return: bool = False
    oracle: bool = False
    credit: int = 3
    attention_rule: str = 'whole'

    def __post_init__(self):
        if not 1 <= self.credit < 4:
            raise ValueError("Transport retains four generations; require 1 <= K < 4")
        if self.attention_rule not in ('whole','kernels'):
            raise ValueError('Unknown attention rule')
        if min(self.fetch_bandwidth, self.inbound_bandwidth, self.overlap_bandwidth) <= 0:
            raise ValueError("Bandwidth must be positive")


class Cache:
    """One S cache, no hidden unlimited retention across switches."""
    def __init__(self):
        self.source = None
        self.blocks = {}             # layer -> expert:helper
        self.target = {}
        self.switches = 0
        self.age = 0
        self.completion_ages = []
        self.was_complete = False
        self.completed_this_source = False
        self.partial = None

    def plan(self, source, target):
        changed = source != self.source
        if changed:
            self.source = source
            self.blocks.clear()
            self.switches += 1
            self.age = 0
            self.was_complete = False
            self.completed_this_source = False
            self.partial = None
        # Hotsets/assignments may change even without S switching. Retain only
        # physically identical replicas; a moved expert must be fetched again.
        self.blocks = {l: {e: g for e, g in es.items() if target.get(l, {}).get(e) == g}
                       for l, es in self.blocks.items()}
        self.target = target
        self.age += 1
        return changed

    def outstanding(self):
        return [(l, {e: g for e, g in es.items() if self.blocks.get(l, {}).get(e) != g})
                for l, es in sorted(self.target.items())
                if any(self.blocks.get(l, {}).get(e) != g for e, g in es.items())]

    def finish_forward(self):
        complete = not self.outstanding()
        if complete and not self.completed_this_source:
            self.completion_ages.append(self.age)
            self.completed_this_source = True
        self.was_complete = complete


def cache_plan(frame, source, count, previous_rows=None, static_hot=None):
    """Fixed helper order and rotated round-robin; no assignment search."""
    target = {}
    active = np.asarray(frame.metadata.get('prefill_sources',frame.rows.sum(axis=(0, 2)) > 0))
    helpers = sorted((g for g in range(frame.n) if g != source),
                     key=lambda g: (bool(active[g]), frame.prediction[g], g))
    for l, typ in enumerate(frame.layer_types):
        if typ == "C0":
            continue
        if static_hot is not None:
            es = static_hot[l, source]
        elif count >= 32:
            es = list(range(source*32, (source+1)*32))
        else:
            # No current-forward routing oracle. Cold start uses expert IDs.
            v = np.zeros(32) if previous_rows is None else previous_rows[l, :, source*32:(source+1)*32].sum(axis=0) - previous_rows[l, source, source*32:(source+1)*32]
            es = [source*32+e for e in sorted(range(32), key=lambda e: (-v[e], e))[:count]]
        target[l] = {int(e): helpers[(i+l+source) % len(helpers)] for i, e in enumerate(es)}
    return target


class Simulator:
    def __init__(self, curve):
        self.curve = curve

    def run(self, f: Frame, *, mode="sync", grouping="fixed2", local_first=False,
            cache=None, parameters=None, static_blocks=None):
        if mode not in ("sync", "lane") or grouping not in ("fixed2", "dynamic", "fullwave"):
            raise ValueError("Unknown mode or grouping")
        p = parameters or Parameters()
        n, L = f.n, f.layers
        if n % 2:
            raise ValueError("fixed2 requires an even number of sources")
        actual_s = f.actual_source
        planned_s = actual_s if p.oracle else int(np.argmax(f.prediction))
        events, sequence, now = [], 0, 0.
        queues, busy = [[] for _ in range(n)], [False]*n
        outputs = np.full((L, n), np.nan)
        attn_end = np.full((L, n), np.nan)
        arrivals = np.full((L, n, n), np.nan)
        copy_starts = np.full((L,n,n),np.nan)
        returned = np.full((L, n, n), np.nan)
        direct_pending = np.zeros((L, n), dtype=int)
        owner_done = np.full((L, n), np.nan)
        pieces = np.zeros((L, n, n), dtype=int)
        local_rows = {}
        pending_publish, pending_copy, started_groups = {}, {}, set()
        comm = [0]*n
        timeline, communication, helper_blocked = [], [], []
        attention_starts = np.full((L,n), np.nan)
        publications = np.full((L,n), np.nan)
        foreign_intervals = [[] for _ in range(n)]
        redirected, eligible, fallback = 0, 0, 0
        eligible_rows = 0.
        eligible_layers, fallback_layers = set(), set()
        ledger = {"fetch": 0, "return_to_owner": 0, "direct_return": 0, "duplicates": 0}
        # Foreign outputs share each owner's finite inbound link.
        inbound_free = [0.]*n
        fetch_queue = list(cache.outstanding()) if cache else []
        fetch_state = {"remaining": 0., "last": 0., "version": 0, "running": False, "block": None}
        waiting_foreign = defaultdict(list)
        extra_mem = [0]*n
        targets = cache.target if cache else {}
        if static_blocks:
            for owner, blocks in static_blocks.items():
                for es in blocks.values():
                    for g in es.values():extra_mem[g] += EXPERT_BYTES
        else:
            for es in targets.values():
                for g in es.values():extra_mem[g] += EXPERT_BYTES

        def emit(t, kind, payload=None):
            nonlocal sequence
            if t < now-1e-7 or not math.isfinite(t):
                raise ValueError(f"Invalid event time {t}, now {now}, {kind}")
            heapq.heappush(events, (max(t, now), sequence, kind, payload))
            sequence += 1

        def task(g, kind, payload, duration, priority=1):
            nonlocal sequence
            queues[g].append((priority, sequence, kind, payload, max(0., duration), now))
            sequence += 1

        def fetch_update():
            if not cache:return
            st = fetch_state
            can_run = p.overlap_fetch or comm[planned_s] == 0
            if st["running"]:
                bw = p.fetch_bandwidth if not p.overlap_fetch or comm[planned_s] == 0 else p.overlap_bandwidth
                done = min(st["remaining"], (now-st["last"])*st.get("bw", bw))
                st["remaining"] -= done
                ledger["fetch"] += done
                st["running"] = False
            st["version"] += 1
            if st["block"] is None and fetch_queue:
                st["block"] = fetch_queue.pop(0)
                st["remaining"] = len(st["block"][1])*EXPERT_BYTES
                if cache.partial and cache.partial[:2] == st["block"]:
                    st["remaining"] = cache.partial[2]
                    cache.partial = None
            if st["block"] is not None and can_run:
                bw = p.overlap_bandwidth if p.overlap_fetch and comm[planned_s] else p.fetch_bandwidth
                st.update(last=now, running=True, bw=bw)
                emit(now+st["remaining"]/bw, "fetch", st["version"])

        def network(g, duration, callback, payload):
            # Measured copy/return intervals, not resident polling kernels.
            duration = max(0., duration)
            if callback == 'arrival':copy_starts[payload]=now
            if p.overlap_fetch and fetch_state["running"]:
                duration *= p.communication_multiplier
            comm[g] += 1
            communication.append((g, now, now+duration))
            emit(now+duration, "network_end", (g, callback, payload))
            fetch_update()

        def try_publish():
            progress = np.array([np.isfinite(outputs[:, s]).sum() for s in range(n)])
            for (l, s), t in list(pending_publish.items()):
                # Slot drain is local owner completion, not global source output.
                if mode == "sync" and l and not np.isfinite(owner_done[l-1, s]):continue
                if mode == "lane" and l >= int(progress.min())+p.credit:continue
                del pending_publish[l, s]
                emit(max(now, t), "dispatch", (l, s))

        def producer_finished(l,s):
            duration=0. if f.dispatch is None else f.dispatch[l,s]
            pending_publish[l,s]=now+max(0.,f.publish[l,s]-duration)
            try_publish()

        def maybe_output(l, s):
            if np.isfinite(returned[l, :, s]).all() and direct_pending[l, s] == 0 and np.isnan(outputs[l, s]):
                # Prevent scheduling the same output twice while reduce is pending.
                outputs[l, s] = math.inf
                emit(now+f.reduce[l, s], "output", (l, s))

        def finish_piece(l, owner, source):
            pieces[l, owner, source] -= 1
            if pieces[l, owner, source] < 0:raise RuntimeError("Duplicate row completion")
            if pieces[l, owner, source] == 0:
                network(owner, f.returns[l, owner, source], "return", (l, owner, source))

        def ready_group(l, owner, sources):
            srcs = tuple(sources)
            vectors = [local_rows[l, owner, s] for s in srcs]
            rows = np.sum(vectors, axis=0)
            w13,w2 = self.curve.stages(rows)
            durations = (w13*f.scale[l,owner]+p.group_overhead_ms/2, w2*f.scale[l,owner]+p.group_overhead_ms/2) if rows.sum() else (0., .02 if f.empty_cost is None else f.empty_cost[l, owner])
            enabled = f.layer_types[l] in ("C4","C128")
            priority = 0 if enabled and ((local_first and owner in srcs) or (cache and planned_s in srcs)) else 1
            delay = 0. if f.launch is None else max(float(f.launch[l, owner, s//2]) for s in srcs)
            emit(now+delay, "enqueue_group", (owner, l, srcs, durations, priority))

        def arrivals_ready(l, owner, s):
            if grouping in ("fixed2","fullwave"):
                pair = s//2*2 if grouping == 'fixed2' else 0
                width = 2 if grouping == 'fixed2' else n
                key = l, owner, pair
                if key not in started_groups and np.isfinite(arrivals[l, owner, pair:pair+width]).all():
                    started_groups.add(key)
                    ready_group(l, owner, range(pair, pair+width))
            # Dynamic batching is done at GPU selection time, after all events
            # at this timestamp have arrived; never at future arrival time.

        for s in range(n):emit(max(0., f.initial[s]+f.gap[0, s]), "attention", (0, s, False))
        fetch_update()
        while events:
            now = events[0][0]
            while events and events[0][0] <= now+1e-10:
                _, _, kind, data = heapq.heappop(events)
                if kind == "attention":
                    l, s, tail = data
                    if p.attention_rule == 'kernels' and f.attention_service and f.attention_service[l][s]:
                        emit(now,"attention_chunk",(l,s,0,now))
                        continue
                    window = 0 if p.attention_rule == 'whole' or f.yield_window is None else f.yield_window[l, s]
                    total = f.attention[l, s]
                    duration = min(.03, total) if tail else max(0., total-min(.03, total)) if window > 0 else total
                    task(s, "attention", (l, s, tail), duration, 0 if local_first and f.layer_types[l] != 'C0' else 1)
                elif kind == "attention_chunk":
                    l,s,i,origin=data
                    ready,duration=f.attention_service[l][s][i]
                    task(s,"attention_chunk",(l,s,i,origin),duration,0 if local_first and f.layer_types[l] != 'C0' else 1)
                elif kind == "task_end":
                    g, task_kind, payload, start = data
                    busy[g] = False
                    if task_kind == "attention_chunk":
                        l,s,i,origin=payload
                        if i+1<len(f.attention_service[l][s]):
                            emit(max(now,origin+f.attention_service[l][s][i+1][0]),"attention_chunk",(l,s,i+1,origin))
                        else:
                            attn_end[l,s]=now
                            producer_finished(l,s)
                    elif task_kind == "attention":
                        l, s, tail = payload
                        window = 0 if p.attention_rule == 'whole' or f.yield_window is None else f.yield_window[l, s]
                        if window > 0 and not tail:
                            emit(now+window, "attention", (l, s, True))
                        else:
                            attn_end[l, s] = now
                            producer_finished(l,s)
                    elif task_kind == "group":
                        l, owner, sources, second, priority = payload
                        if second is not None:
                            task(g,"group",(l,owner,sources,None,priority),second,0)
                        else:
                            for s in sources:finish_piece(l, owner, s)
                    elif task_kind == "foreign":
                        l, owner, sources, vectors, second = payload
                        if second is not None:
                            task(g,"foreign",(l,owner,sources,vectors,None),second,1)
                            continue
                        for s,rows in zip(sources,vectors):
                            size = int(rows.sum())*RESULT_BYTES
                            bw = p.overlap_bandwidth if comm[owner] else p.inbound_bandwidth
                            destination = s if p.direct_return else owner
                            start_link = max(now, inbound_free[destination])
                            end_link = start_link+size/bw
                            inbound_free[destination] = end_link
                            if p.direct_return:ledger["direct_return"] += size
                            else:ledger["return_to_owner"] += size
                            network(destination, end_link-now, "direct_piece" if p.direct_return else "piece", (l, owner, s))
                elif kind == "dispatch":
                    l,s=data
                    network(s,0. if f.dispatch is None else f.dispatch[l,s],'publish',data)
                elif kind == "publish":
                    l, s = data
                    publications[l,s] = now
                    for owner in range(n):
                        if mode == 'lane' and l and not np.isfinite(returned[l-1,owner,s]):
                            pending_copy[l,owner,s]=now
                        else:network(owner, f.copy[l, owner, s], "arrival", (l, owner, s))
                elif kind == "network_end":
                    g, callback, payload = data
                    comm[g] -= 1
                    fetch_update()
                    emit(now, callback, payload)
                elif kind == "arrival":
                    l, owner, s = data
                    arrivals[l, owner, s] = now
                    v = f.rows[l, s, owner*32:(owner+1)*32].copy()
                    pieces[l, owner, s] = 1
                    blocks = static_blocks.get(owner, {}) if static_blocks and owner == planned_s else cache.blocks if cache and owner == planned_s else {}
                    selected = static_blocks.get(owner, {}) if static_blocks and owner == planned_s else targets if owner == planned_s else {}
                    es = blocks.get(l, {})
                    expected = selected.get(l, {})
                    if any(es.get(e) != helper for e,helper in expected.items()):es = {}
                    # All sources except the owner are candidates; row eligibility
                    # additionally requires publishing before the owner's attention.
                    earlier = s != owner and (not np.isfinite(attn_end[l, owner]) or attn_end[l, s] < attn_end[l, owner])
                    if earlier and selected.get(l):
                        eligible += 1
                        eligible_layers.add((l,owner))
                        eligible_rows += sum(v[e-owner*32] for e in selected[l])
                        if not es:
                            fallback += 1
                            fallback_layers.add((l,owner))
                    foreign = defaultdict(lambda: np.zeros(32))
                    if earlier:
                        for e, helper in es.items():
                            count = v[e-owner*32]
                            if count:
                                foreign[helper][e-owner*32] = count
                                v[e-owner*32] = 0
                                redirected += int(count)
                    for helper, rv in foreign.items():
                        if p.direct_return:direct_pending[l, s] += 1
                        else:pieces[l, owner, s] += 1
                        duplicate = int(rv.sum())*TOKEN_BYTES if p.pessimistic_duplicates else 0
                        ledger["duplicates"] += duplicate
                        emit(now+duplicate/p.overlap_bandwidth, "enqueue_foreign", (helper, l, owner, s, rv))
                    local_rows[l, owner, s] = v
                    arrivals_ready(l, owner, s)
                elif kind == "enqueue_group":
                    g, l, sources, durations, priority = data
                    task(g, "group", (l, g, sources,durations[1],priority), durations[0], priority)
                elif kind == "enqueue_foreign":
                    helper, l, owner, s, rv = data
                    waiting_foreign[helper,l,owner].append((s,rv))
                elif kind == "piece":finish_piece(*data)
                elif kind == "direct_piece":
                    l, owner, s = data
                    direct_pending[l, s] -= 1
                    maybe_output(l, s)
                elif kind == "return":
                    l, owner, s = data
                    returned[l, owner, s] = now
                    key=l+1,owner,s
                    if key in pending_copy:
                        del pending_copy[key]
                        network(owner,f.copy[l+1,owner,s],"arrival",key)
                    if np.isfinite(returned[l, owner]).all():
                        owner_done[l, owner] = now
                        try_publish()
                    maybe_output(l, s)
                elif kind == "output":
                    l, s = data
                    outputs[l, s] = now
                    if l+1 < L:emit(now+f.gap[l+1, s], "attention", (l+1, s, False))
                    try_publish()
                elif kind == "fetch":
                    st = fetch_state
                    if data != st["version"]:continue
                    l, es = st["block"]
                    cache.blocks.setdefault(l, {}).update(es)
                    ledger["fetch"] += st["remaining"]
                    st.update(block=None, remaining=0., running=False)
                    fetch_update()
                else:raise RuntimeError(kind)

            if np.isfinite(outputs).all():
                # No free post-forward prefetch: the next frame begins immediately.
                fetch_update()
                if cache and fetch_state["block"] is not None:
                    cache.partial = (*fetch_state["block"], fetch_state["remaining"])
                break

            if grouping == "dynamic":
                for owner in range(n):
                    if busy[owner]:continue
                    for l in range(L):
                        sources = [s for s in range(n) if np.isfinite(arrivals[l, owner, s]) and (l, owner, s) not in started_groups]
                        if sources:
                            started_groups.update((l, owner, s) for s in sources)
                            ready_group(l, owner, sources)
                            break
                # Process zero-delay group enqueues before scheduling another task.
                if events and events[0][0] <= now+1e-10:continue

            for key, waiting in list(waiting_foreign.items()):
                g,l,owner=key
                if grouping == "dynamic" and busy[g]:continue
                batches = [waiting] if grouping == "dynamic" else [[x] for x in waiting]
                for batch in batches:
                    sources=tuple(x[0] for x in batch);vectors=[x[1] for x in batch]
                    w13,w2=self.curve.stages(np.sum(vectors,axis=0))
                    coefficient=f.scale[l,owner]*p.helper_gemm_multiplier
                    task(g,"foreign",(l,owner,sources,vectors,w2*coefficient+p.group_overhead_ms/2),w13*coefficient+p.group_overhead_ms/2,1)
                del waiting_foreign[key]

            for g in range(n):
                if busy[g] or not queues[g]:continue
                idx = min(range(len(queues[g])), key=lambda i: queues[g][i][:2])
                priority, seq, kind, payload, duration, release = queues[g].pop(idx)
                busy[g] = True
                timeline.append({"gpu": g, "kind": kind, "layer": payload[0], "start": now, "end": now+duration, "ready": release,
                                 "stage": ("w13" if payload[3] is not None else "w2") if kind == "group" else None,
                                 "sources": list(payload[2]) if kind in ("group","foreign") else [g]})
                if kind in ("attention", "attention_chunk") and np.isnan(attention_starts[payload[0],g]):
                    attention_starts[payload[0],g] = now
                if kind == "foreign":foreign_intervals[g].append((now,now+duration))
                if kind == "group" and f.metadata.get("actual_source_by_layer",[actual_s]*L)[payload[0]] in payload[2]:
                    # Delay specifically attributable to an already running foreign
                    # group; ordinary queueing is reported separately in timeline.
                    delay = sum(max(0.,min(now,end)-max(release,start)) for start,end in foreign_intervals[g])
                    helper_blocked.append(delay)
                emit(now+duration, "task_end", (g, kind, payload, now))

        if not np.isfinite(outputs).all():
            raise RuntimeError(f"Deadlock in {f.case}/{f.forward}: {np.argwhere(~np.isfinite(outputs))[:10].tolist()}")
        if cache:cache.finish_forward()
        layer_sources = f.metadata.get("actual_source_by_layer", [actual_s]*L)
        critical = np.array([outputs[l,s]-attn_end[l,s] for l,s in enumerate(layer_sources)])
        latest_out = np.argmax(outputs, axis=1)
        latest_attn = np.argmax(attn_end, axis=1)
        return {"case": f.case, "forward": f.forward, "duration_ms": float(outputs[-1].max()-f.initial.min()),
                "critical_ms": critical.tolist(), "attention_ends": attn_end.tolist(), "outputs": outputs.tolist(),
                "copy_starts":copy_starts.tolist(),"owner_returns":returned.tolist(),
                "attention_starts":attention_starts.tolist(),"publications":publications.tolist(),"arrivals":arrivals.tolist(),
                "helper_s_blocked_ms": describe(helper_blocked), "new_straggler_fraction": float(np.mean(latest_out != latest_attn)),
                "bytes": ledger, "extra_memory_bytes": extra_mem, "fallback_fraction": len(fallback_layers)/len(eligible_layers) if eligible_layers else 0.,
                "eligible_layer_count":len(eligible_layers),"fallback_layer_count":len(fallback_layers),"eligible_cached_expert_rows":eligible_rows,
                "redirected_expert_rows": redirected, "cache_hit_fraction": redirected/eligible_rows if eligible_rows else None,
                "timeline": timeline, "communication": communication, "planned_source": planned_s,
                "max_source_layer_lead": int(max((np.count_nonzero(outputs <= t, axis=0).max()-np.count_nonzero(outputs <= t, axis=0).min()
                                                  for t in sorted(set(outputs.ravel()))[:-1]), default=0))}
