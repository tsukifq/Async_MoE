"""EP8 R2 policy without per-layer cross-rank work counters."""
import os

import torch
import triton
import triton.language as tl

from .v2_replica_layout import validate_layout

USE_H20_TIMING = os.getenv("ASYNC_MOE_PROFILE", "h20-ep8") == "h20-ep8"
POLICY = os.getenv("EP_STREAMING_R2_POLICY", "volume")
if POLICY not in ("primary", "block", "volume", "idle", "local"):
    raise ValueError(f"Unsupported R2 policy {POLICY}")
GAIN = int(os.getenv("EP_STREAMING_R2_GAIN", "2"))
GAP = int(os.getenv("EP_STREAMING_R2_GAP", "4"))
MIN_TOKENS = int(os.getenv("EP_STREAMING_R2_MIN_TOKENS", "0"))
if not (0 <= GAIN <= 64 and 0 <= GAP <= 256 and 0 <= MIN_TOKENS <= 4096):
    raise ValueError("Invalid R2 threshold")


OPTIONS = {'balanced': (1, 160, 48), 'lean': (0, 64, 64), 'adaptive': (1, 128, 0)}
ADAPT, SCALE, PRICE = OPTIONS[os.getenv('EP_STREAMING_R2_BALANCE', 'balanced')]



# H20, DSV4 Flash, 4096. One intercept per active rank per layer.
_R4 = (0.30825684329644326, 7.795054650080387, 0.8648731117666727, 0.4173278262489072)
_R4_LAYERS = (0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1)


def _estimate(raw, pairs, squares):
    if not len(raw) == len(pairs) == len(squares) == 8:
        return None
    a, b, c, d = _R4
    out = []
    for q, p, s in zip(raw, pairs, squares):
        cross = p - (s + q) // 2
        if (not 0 <= q <= 4096 or not q <= s <= q*q or cross < 0
                or (q + s) % 2 or (q == 0 and p)):
            return None
        out.append(a + b * (q / 4096) + (c * s + d * cross) / 16777216 if q else 0.0)
    return tuple(out)


def _pack(pressure):
    # Bit 60 is a sentinel outside the 8x5 bits. Force one signed i64
    # specialization, including steps with high DP ranks entirely idle.
    return (1 << 60) | sum(v << (5 * j) for j, v in enumerate(pressure))


def _words(counts, meta, rank):
    base = tuple(min(15, (n + 255) // 256) for n in counts)
    code = _pack(base)
    if meta is None or len(meta) != 3 or meta[0] != counts:
        return (code, code), None
    pred = _estimate(*meta)
    if pred is None:
        return (code, code), None
    origin = pred[rank]
    corrected = tuple(x + min(4, max(0, round((t - origin) * 4)))
                      for x, t in zip(base, pred))
    return (code, _pack(corrected)), pred


@triton.jit(do_not_specialize=["n", "pressure"])
def _place(ids, alternatives, result, n, pressure, rank: tl.constexpr,
           METHOD: tl.constexpr, GAIN: tl.constexpr, GAP: tl.constexpr, BLOCK: tl.constexpr,
           ADAPT: tl.constexpr, SCALE: tl.constexpr, PRICE: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, 8)
    offset = i[:, None] * 6 + k[None, :]
    valid = (i[:, None] < n) & (k[None, :] < 6)
    a = tl.load(ids + offset, valid, other=-1).to(tl.int32)
    owner = tl.maximum(a, 0) // 34
    other = tl.load(alternatives + a, a >= 0, other=-1)
    dest = tl.maximum(other, 0) // 34
    # EPLB chooses a physical copy independently for each logical top-k slot.
    allowed = (a >= 0) & (other >= 0)
    if METHOD == 0 or METHOD == 1:
        counts = tl.histogram(tl.reshape(owner, (BLOCK * 8,)), 8,
                              mask=tl.reshape(a >= 0, (BLOCK * 8,)))
        src = tl.reshape(tl.gather(counts, tl.reshape(owner, (BLOCK * 8,)), 0), (BLOCK, 8))
        dst = tl.reshape(tl.gather(counts, tl.reshape(dest, (BLOCK * 8,)), 0), (BLOCK, 8))
        delta = src - dst
        if METHOD == 1:
            p = pressure.to(tl.uint64)
            here = ((p >> (5 * owner)) & 31).to(tl.int32)
            there = ((p >> (5 * dest)) & 31).to(tl.int32)
            delta += (here - there) * GAIN
        allowed &= delta > GAP
        # Spread choices across tokens, top-k slots and DP ranks deterministically.
        stripe = (i[:, None] * 37 + k[None, :] * 13 + rank * 23) & 127
        if PRICE > 0:
            # Six occurrences fit in a four-bit counter. Estimate the increment
            # in visits for one route; simultaneous moves can interact.
            visits = tl.sum(tl.where(a >= 0, 1 << (4 * owner), 0), 1)
            last = (((visits[:, None] >> (4 * owner)) & 15) == 1).to(tl.int32)
            occupied = (((visits[:, None] >> (4 * dest)) & 15) != 0).to(tl.int32)
            stripe += (1 - last - occupied) * PRICE
        if ADAPT == 1:
            # All eligible rows in this block compete for the same two ranks.
            # With just one overloaded pair, outgoing + incoming counts this
            # edge twice, corresponding to the two-sided load change.
            has_copy = tl.reshape(other >= 0, (BLOCK * 8,))
            out_hist = tl.histogram(tl.reshape(owner, (BLOCK * 8,)), 8, mask=has_copy)
            in_hist = tl.histogram(tl.reshape(dest, (BLOCK * 8,)), 8, mask=has_copy)
            outgoing = tl.reshape(tl.gather(out_hist, tl.reshape(owner, (BLOCK * 8,)), 0), (BLOCK, 8))
            incoming = tl.reshape(tl.gather(in_hist, tl.reshape(dest, (BLOCK * 8,)), 0), (BLOCK, 8))
            allowed &= stripe * (outgoing + incoming) < (delta - GAP) * SCALE
        else:
            allowed &= stripe < SCALE
    elif METHOD == 2:
        p = pressure.to(tl.uint64)
        allowed &= (((p >> (5 * dest)) & 31) == 0) & (((p >> (5 * owner)) & 31) != 0)
    else:
        allowed &= dest == rank
    tl.store(result + offset, tl.where(allowed, other, a), valid)


class RouteTable:
    def __init__(self, metadata, rank):
        self.rank = rank
        layout = metadata.physical_to_logical_map_cpu.tolist()
        mapping = validate_layout(layout, 8)
        alternatives = [[-1] * 272 for _ in layout]
        for l, values in enumerate(mapping):
            for e, alt in enumerate(values):
                if alt:
                    alternatives[l][(e // 32) * 34 + e % 32] = alt - 1
        self.alts = torch.tensor(alternatives, device="cuda", dtype=torch.int32).unbind()
        self.method = {"primary": -1, "block": 0, "volume": 1, "idle": 2, "local": 3}[POLICY]
        self.previous = None
        self.codes = None
        self.pred = None

    def route(self, ids, layer):
        n = ids.shape[0]
        if self.method < 0 or n < max(1, MIN_TOKENS):
            return ids
        if n > 4096 or ids.shape[1] != 6 or not ids.is_contiguous():
            raise ValueError("Expected fixed EP8 4k top-6")
        from sglang.srt.model_executor.forward_context import get_forward_context
        ctx = get_forward_context()
        counts = ctx.moe_single_slot_counts
        if counts is None or len(counts) != 8 or counts[self.rank] != n:
            return ids
        # The fitted timing coefficients only describe H20.
        meta = getattr(ctx, "moe_time_meta", None) if USE_H20_TIMING else None
        key = (counts, meta)
        if self.previous != key:
            self.codes, self.pred = _words(counts, meta, self.rank)
            self.previous = key
        code = self.codes[_R4_LAYERS[layer]]
        output = torch.empty_like(ids)
        _place[(triton.cdiv(n, 128),)](
            ids, self.alts[layer], output, n, code,
            self.rank, self.method, GAIN, GAP, 128, ADAPT, SCALE, PRICE, num_warps=4)
        return output
