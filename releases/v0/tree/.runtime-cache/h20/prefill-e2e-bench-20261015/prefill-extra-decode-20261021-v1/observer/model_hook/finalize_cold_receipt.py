"""Cold CPU metadata only: no graph query, scheduler introspection or readback."""
import hashlib
from pathlib import Path
import sys

SCRATCH=('x','scales_storage','gate','down','down_scales_storage','result')
DESCRIPTORS=('starts','counts','destinations','psum','retire_totals','retire_known')


def file_receipt(path):
    path=Path(path).resolve()
    with path.open('rb')as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=str(path),SHA256=digest)

def snapshot(dispatch, *, rank, service, native_path, candidate, modules=None):
    modules=sys.modules if modules is None else modules
    owner=service._POOLS.get(id(dispatch.buffer));pool=owner.pool if owner else None
    leases=pool.leases if pool else None
    result=dict(rank=rank,candidate=candidate,native_scaleup_source=dispatch.buffer.scaleup_rank_idx,
        native=file_receipt(native_path),row_enabled=service.enabled(),
        row_source_parallel=[x.row.source_parallel_return for x in leases]if leases else None,
        context_assignments=[list(x.row.context_assignment)for x in leases]if leases else None,
        source_parallel=[x.tokens.source_parallel_return for x in leases]if leases else None,
        row_local_dispatch_first=[x.tokens.local_dispatch_first for x in leases]if leases else None,
        row_slots=[bool(getattr(x.row,'row_slots',False))for x in leases]if leases else None,
        stream_count=[getattr(x.row,'stream_count',1)for x in leases]if leases else None,
        slot_policy=[x.row.slot_config.policy for x in leases]if leases else None,
        K=[x.row.slot_config.slots for x in leases]if leases else None,
        control_bytes=[x.row.control_storage.numel()for x in leases]if leases else None,
        scratch_rows=[x.row.config.batch_capacity for x in leases]if leases else None,
        SMs=[x.row.num_sms for x in leases]if leases else None,
        expert_remap=[x.row.expert_remap for x in leases]if leases else None,
        empty_node_update=[x.row.empty_node_update for x in leases]if leases else None,
        banks=[dict(reset_stream=x.row.stream.cuda_stream,control=x.row.control_storage.data_ptr(),
            private_output=x.tokens.output.data_ptr(),descriptors=[{f:getattr(d,f).data_ptr()for f in DESCRIPTORS}for d in x.row.descriptors])for x in leases]if leases else None,
        global_contexts=[dict(index=c.index,stream=c.stream.cuda_stream,scratch={f:getattr(c.scratch,f).data_ptr()for f in SCRATCH})for c in pool.shared_contexts.contexts]if pool and pool.shared_contexts else None,
        notices=[s.cuda_stream for s in owner.streams]if owner else None,
        drain=owner.drain.cuda_stream if owner else None,runtime_files={})
    for name,module in tuple(modules.items()):
        if name.startswith('sglang.srt.layers.moe.deepep_')and getattr(module,'__file__',None):
            result['runtime_files'][name]=file_receipt(module.__file__)
    return result
