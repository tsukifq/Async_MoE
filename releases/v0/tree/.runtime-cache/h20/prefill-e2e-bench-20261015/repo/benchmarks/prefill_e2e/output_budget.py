"""CPU-only reservations for ordinary, one-token-per-forward overlap decoding.

A reservation is scheduling state, not a completion or a KV lifetime fence.
Only the original result processor may publish output and release resources.
Speculative/PD/PP/DLLM paths do not enable these reservations.
"""


def exhausted(req):
    return (req.pending_output_tokens > 0 and
            len(req.output_ids) + req.pending_output_tokens >=
            req.sampling_params.max_new_tokens)


def reserve(batch):
    """Snapshot output-producing requests; intermediate chunks produce no output."""
    if not (batch.forward_mode.is_extend() or batch.forward_mode.is_decode()):
        return ()
    selected = tuple(req for req in batch.reqs if req is not batch.chunked_req)
    for req in selected:
        if exhausted(req):
            raise RuntimeError('output budget exhausted before submission: ' + req.rid)
        req.pending_output_tokens += 1
    return selected


def resolve(requests):
    """Called after the unmodified result processor, including aborted requests."""
    for req in requests:
        if req.pending_output_tokens <= 0:
            raise RuntimeError('unbalanced output reservation: ' + req.rid)
        req.pending_output_tokens -= 1
