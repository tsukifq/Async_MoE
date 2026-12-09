"""Experimental contiguous MoE row alignment; no CUDA import in this module."""
import os


def resolve_expert_alignment(environ=None):
    value = (os.environ if environ is None else environ).get("SGLANG_ASYNCEP_MOE_EXPERT_ALIGNMENT", "128")
    if value not in ("64", "128"):
        raise ValueError("SGLANG_ASYNCEP_MOE_EXPERT_ALIGNMENT must be 64 or 128")
    return int(value)


MOE_EXPERT_ALIGNMENT = resolve_expert_alignment()


def resolve_tail_marker(environ=None):
    value = (os.environ if environ is None else environ).get("SGLANG_ASYNCEP_MOE_TAIL_MARK_INVALID", "0")
    if value not in ("0", "1"):
        raise ValueError("SGLANG_ASYNCEP_MOE_TAIL_MARK_INVALID must be 0 or 1")
    return value == "1"


MOE_TAIL_MARK_INVALID = resolve_tail_marker()


def configure_expert_alignment(backend, alignment=MOE_EXPERT_ALIGNMENT):
    if alignment == 128:
        return  # Default-off preserves the existing backend initialization.
    if alignment != 64:
        raise ValueError("Experimental MoE row alignment must be 64 or 128")
    setter = getattr(backend, "set_mk_alignment_for_contiguous_layout", None)
    getter = getattr(backend, "get_mk_alignment_for_contiguous_layout", None)
    if not callable(setter) or not callable(getter):
        raise RuntimeError("BM64 requires DeepGEMM's contiguous-layout alignment API")
    setter(64)
    if getter() != 64:
        raise RuntimeError("DeepGEMM rejected contiguous-layout BM64")
