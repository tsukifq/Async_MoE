"""Tensor contract for asynchronous prefill."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _lane_signature(backend: str) -> int:
    # Keep the established wire ID for source lanes. Mixed versions must
    # never mistake a legacy merged batch for an async submission.
    return 2 if backend in ("async", "auto") else -1


@dataclass(frozen=True)
class Config:
    """Static geometry shared by all ranks. Expert IDs address physical slots."""

    num_max_tokens_per_rank: int
    hidden: int
    num_experts: int
    num_topk: int
    use_fp8_dispatch: bool = False
    expert_alignment: int = 1

    def __post_init__(self):
        dims = (
            self.num_max_tokens_per_rank,
            self.hidden,
            self.num_experts,
            self.num_topk,
        )
        if any(type(n) is not int or n <= 0 for n in dims):
            raise ValueError(
                "Capacity, hidden width, expert count and top-k must be positive integers"
            )
        if type(self.use_fp8_dispatch) is not bool:
            raise TypeError("use_fp8_dispatch must be a boolean")
        a = self.expert_alignment
        if type(a) is not int or not 1 <= a <= 128 or a & (a - 1):
            raise ValueError("Expert alignment must be a power of two in [1, 128]")
        if self.hidden % 128:
            raise ValueError("Expected a hidden width divisible by 128")
        if self.num_topk > min(32, self.num_experts) or self.num_experts > 2048:
            raise ValueError("Expected top-k <= 32 and top-k <= num_experts <= 2048")

    def local_experts(self, world: int) -> int:
        if world < 2 or self.num_experts % world:
            raise ValueError("Experts must divide evenly over at least two ranks")
        local = self.num_experts // world
        if local > 512:
            raise ValueError("DeepEP 2.6 supports up to 512 local experts")
        if (
            world
            * (
                self.num_max_tokens_per_rank * min(local, self.num_topk)
                + self.expert_alignment * local
            )
            >= 2**31
        ):
            raise ValueError("Expanded row capacity exceeds int32 indexing")
        return local

    def lane_rows(self, world: int, tokens: int) -> int:
        """Safe local FFN row bound for one source, independent of gate skew."""
        local = self.local_experts(world)
        if type(tokens) is not int or not 0 <= tokens <= self.num_max_tokens_per_rank:
            raise ValueError("Expected a host token count within the buffer capacity")
        routes = tokens * min(local, self.num_topk)
        alignment = self.expert_alignment
        # Only nonempty experts may add a gap before a subsequent expert.
        bound = routes + min(routes, local - 1) * (alignment - 1)
        return (bound + alignment - 1) // alignment * alignment

    def source_rows(self, counts, world, rank, local_tokens):
        if counts is None:
            return None
        if not isinstance(counts, (tuple, list)) or len(counts) != world:
            raise ValueError("source_tokens must contain one host integer per EP rank")
        rows = tuple(self.lane_rows(world, n) for n in counts)
        if counts[rank] != local_tokens:
            raise ValueError("source_tokens disagrees with the local input")
        return rows

    def backend_for(
        self, requested: str, *, world: int, nvlink: int, protocol: int, arch: int
    ) -> tuple[str, str]:
        """Validate source lanes before allocating symmetric memory.

        Older callers can still pass "auto". Both spellings require the
        same extension, topology and geometry.
        """
        if _lane_signature(requested) < 0:
            raise ValueError("Buffer requires the async backend")
        local = self.local_experts(world)
        if protocol != 1:
            raise RuntimeError("Missing Async MoE prefill-lane extension v1")
        if world not in (2, 4, 8) or nvlink != world or arch != 9:
            raise RuntimeError("Prefill lanes require EP2, EP4 or EP8 in one Hopper NVLink domain")
        if self.hidden % 256:
            raise RuntimeError("Prefill lanes use 256-element BF16 reduction tiles")
        if local > 256:
            raise RuntimeError("Prefill lanes support up to 256 local experts")
        return "async", "one CUDA stream per source rank"


@dataclass(frozen=True)
class Batch:
    """Borrowed expert-major rows on the callback's CUDA stream.

    Expert i owns [expert_starts()[i], expert_ends[i]). Alignment gaps
    and the unused suffix have unspecified contents.
    source_rank identifies the sending EP rank for these rows.
    """

    x: torch.Tensor
    scales: torch.Tensor | None
    weights: torch.Tensor
    expert_ends: torch.Tensor
    first_expert: int
    source_rank: int
    expert_alignment: int = 1

    def expert_starts(self) -> torch.Tensor:
        import torch

        a = self.expert_alignment
        ends = self.expert_ends
        return torch.cat((ends.new_zeros(1), (ends[:-1] + a - 1) // a * a))

    def row_experts(self) -> torch.Tensor:
        """Return global physical IDs and -1 for gaps or unused rows."""
        import torch

        rows = torch.arange(self.x.size(0), dtype=self.expert_ends.dtype, device=self.x.device)
        local = torch.searchsorted(self.expert_ends, rows, right=True)
        valid = local < self.expert_ends.numel()
        if self.expert_alignment > 1:
            start = self.expert_starts()[local.clamp_max(self.expert_ends.numel() - 1)]
            valid &= rows >= start
        return torch.where(valid, self.first_expert + local, -1)

    def weight(self, output: torch.Tensor) -> torch.Tensor:
        """Reference gate multiply for unweighted rows. Skip for a fused W2."""
        import torch

        if output.shape != self.x.shape or output.device != self.x.device:
            raise ValueError("Expected one expert output per input row on the same device")
        # FP32 gates promote the multiplication. An explicit BF16 destination
        # avoids materializing a full FP32 input and product on CUDA.
        if output.dtype not in (torch.float32, torch.bfloat16):
            output = output.float()
        with torch.no_grad():
            rows = torch.empty(output.shape, device=output.device, dtype=torch.bfloat16)
            return torch.mul(output, self.weights[:, None], out=rows)


def validate_input(config: Config, x, ids, weights, device, index_dtype):
    import torch

    def require(tensor, shape, dtype, name):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != device
            or tensor.dtype != dtype
            or tuple(tensor.shape) != shape
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous {name} {shape} of dtype {dtype} on {device}")

    if not isinstance(ids, torch.Tensor) or ids.ndim != 2:
        raise ValueError("topk_idx must be a matrix")
    n = ids.size(0)
    if n > config.num_max_tokens_per_rank:
        raise ValueError("Local token count exceeds buffer capacity")
    require(ids, (n, config.num_topk), index_dtype, "topk_idx")
    require(weights, (n, config.num_topk), torch.float32, "topk_weights")
    if config.use_fp8_dispatch:
        if not isinstance(x, tuple) or len(x) != 2:
            raise ValueError("FP8 dispatch requires an (activation, scales) tuple")
        require(x[0], (n, config.hidden), torch.float8_e4m3fn, "FP8 activation")
        require(x[1], (n, config.hidden // 128), torch.float32, "scales")
    else:
        require(x, (n, config.hidden), torch.bfloat16, "activation")


def invalid_routes(ids, weights, num_experts: int):
    """Device scalar. Only evaluated in opt-in collective validation."""
    import torch

    ordered = ids.sort(dim=1).values
    repeated = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)
    invalid = (ids < -1) | (ids >= num_experts) | ~torch.isfinite(weights)
    return invalid.any() | repeated.any()
