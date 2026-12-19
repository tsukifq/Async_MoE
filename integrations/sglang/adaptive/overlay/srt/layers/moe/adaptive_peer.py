"""One receive buffer per GPU for the opt-in single-node update path."""

import torch
import torch.distributed as dist

from .adaptive_policy import PRIMARY, R


def outgoing(order, rank):
    """Return the destination's receive index for each primary we own.

    All ranks see the same sorted plan. Every destination filters it to get
    its local rows. Count *all* writers to match that ordering, even when
    this rank has no transfer for the first few rows.
    """
    offsets = [0] * R
    for move in order:
        dest, expert = move[1], move[4]
        if expert // PRIMARY == rank:
            yield move, offsets[dest]
        offsets[dest] += 1


class PeerInbox:
    """Keep remote mappings alive for the entire lifetime of the controller."""

    def __init__(self, shape, device, group, rank):
        if device.type != "cuda" or shape[1] < R:
            raise ValueError("Peer staging needs a CUDA EP8 receiver")
        if dist.get_world_size(group) != R or dist.get_rank(group) != rank:
            raise ValueError("Peer staging needs an ordered EP8 group")
        import torch.distributed._symmetric_memory as symm

        self.rank = rank
        self.group = group
        self.local = symm.empty(shape, dtype=torch.uint8, device=device)
        self.handle = symm.rendezvous(self.local, group=group)
        self.buffers = tuple(self.handle.get_buffer(r, shape, torch.uint8) for r in range(R))
        if any(buf.device != device for buf in self.buffers):
            raise RuntimeError("Expected local CUDA mappings for all EP8 peers")

    def complete(self, ack):
        # Every rank participates, including idle senders. This collective
        # follows the peer writes on the staging stream. A second collective
        # after publication protects the next reuse of these same addresses.
        return dist.all_reduce(ack, group=self.group, async_op=True)

    def warmup(self, ack):
        marker = torch.full((1,), self.rank, dtype=torch.uint8, device=self.local.device)
        for buf in self.buffers:
            buf[0, self.rank : self.rank + 1].copy_(marker)
        self.complete(ack).wait()
        if self.local[0, :R].tolist() != list(range(R)):
            raise RuntimeError("Unexpected EP8 peer order")

    def targets(self, order):
        for move, row in outgoing(order, self.rank):
            yield self.buffers[move[1]][row], move
