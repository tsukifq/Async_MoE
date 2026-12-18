"""Collective validation and lifetime tests. Run with torchrun on two GPUs."""

import argparse
import json
import os

import deep_ep
import torch
import torch.distributed as dist

from async_moe import Buffer, Config


def expect(error, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"Expected {error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["public", "async"], default="async")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    group = dist.group.WORLD
    rank = group.rank()
    assert group.size() == 2
    cfg = Config(64, 2048, 64, 4)
    settings = {"backend": args.backend, "validate": True}
    # Mismatched geometry is caught before symmetric allocation.
    expect(ValueError, Buffer, group, Config(64 + rank, 2048, 64, 4), **settings)
    x = torch.ones((5, 2048), device="cuda", dtype=torch.bfloat16) * (rank + 1)
    ids = torch.tensor([[0, 32, 1, 33]], dtype=deep_ep.topk_idx_t, device="cuda").repeat(5, 1)
    weights = torch.full((5, 4), 0.25, device="cuda")
    counts = [5, 5]
    other = torch.cuda.Stream()
    with Buffer(group, cfg, **settings) as buf:
        expect(ValueError, buf.set_backend, "async" if rank == 0 else "public")
        if args.backend == "public":
            expect(RuntimeError, buf.set_backend, "async")
        # Only one rank has a bad input in each case.
        expect(ValueError, buf.dispatch, x[:4] if rank == 0 else x, ids, weights)
        for bad in (-2, 64, 32):
            routes = ids.clone()
            if rank == 0:
                routes[0, 0] = bad
            expect(ValueError, buf.dispatch, x, routes, weights)
        expect(
            ValueError,
            buf.dispatch,
            x,
            ids,
            weights,
            source_tokens=[5, 1] if rank == 0 else counts,
        )
        handle = buf.dispatch(x, ids, weights, source_tokens=counts)
        expect(RuntimeError, buf.dispatch, x, ids, weights)
        expect(RuntimeError, buf.close)
        expect(RuntimeError, buf.set_backend, "public")
        expect(
            ValueError,
            buf.combine,
            handle,
            lambda b: b.x,
            experts_ready=torch.cuda.Event(),
        )

        def identity(batch):
            return batch.weight(batch.x)

        result = buf.combine(handle, identity)
        expect(ValueError, buf.combine, handle, identity)
        with torch.cuda.stream(other):
            y = result.wait().clone()
            z = result.wait(release=True).clone()
        other.synchronize()
        assert result.query() and result.query(release=True)
        assert torch.equal(y, x) and torch.equal(z, x)

        # Callback contract errors are re-raised collectively after the
        # outstanding receive/return protocol has been submitted.
        handle = buf.dispatch(x, ids, weights, source_tokens=counts)
        expect(
            ValueError if rank == 0 else RuntimeError,
            buf.combine,
            handle,
            (lambda batch: batch.x.float()) if rank == 0 else identity,
        )
        expect(RuntimeError, buf.dispatch, x, ids, weights)
    buf.close()
    expect(RuntimeError, buf.dispatch, x, ids, weights)

    def abandoned():
        with Buffer(group, cfg, **settings) as temp:
            dispatched = temp.dispatch(x, ids, weights, source_tokens=counts)
            if rank == 0:
                raise LookupError("Application cancelled the pending FFN")
            temp.combine(dispatched, identity)

    expect(LookupError if rank == 0 else RuntimeError, abandoned)
    if rank == 0:
        print(
            json.dumps({"backend": args.backend, "protocol_checks": "passed"}),
            flush=True,
        )
    deep_ep.destroy_all_managed_nccl_comm()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
