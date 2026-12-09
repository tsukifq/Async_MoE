"""Physical primary and replica slots for the EP8 fixed-R2 service."""
import os

MODE = os.environ.get("SGLANG_DEEPEP_V2_REPLICA_MODE", "off")
if MODE not in ("off", "static", "rawopt"):
    raise ValueError("Unknown v2 replica mode: " + MODE)


def validate_layout(layout, world):
    if world != 8 or len(layout) != 43:
        raise ValueError("The EP8 R2 layout requires eight ranks and 43 layers")
    maps = []
    for row in layout:
        if len(row) != 272 or any(type(e) is not int for e in row):
            raise ValueError("Expected 272 integral physical expert slots")
        mapping = [0] * 256
        for rank in range(world):
            start = rank * 34
            if row[start:start+32] != list(range(rank*32, rank*32+32)):
                raise ValueError("Primary partition differs from the EP8 router")
            for slot in (32,33):
                expert = row[start+slot]
                if not 0 <= expert < 256 or expert//32 == rank or mapping[expert]:
                    raise ValueError("Expected a unique foreign expert in each replica slot")
                mapping[expert] = start + slot + 1
        maps.append(mapping)
    return maps


# Public checkpoint shards are split into gate/up and down projections.
SHARDS = {
    "w13_weight": ("w1", "w3"),
    "w13_weight_scale_inv": ("w1", "w3"),
    "w2_weight": ("w2",),
    "w2_weight_scale_inv": ("w2",),
}


def record_loaded(layer, param, shard, local, logical):
    for name, shards in SHARDS.items():
        if param is getattr(layer, name, None) and shard in shards:
            # Checkpoint loading can use multiple executor threads.
            receipts = layer.__dict__.setdefault("_v2_replica_loads", {})
            if receipts.setdefault((local, name, shard), logical) != logical:
                raise ValueError(f"Conflicting logical weights for layer {layer.layer_id} slot {local}")
            return


def verify_loaded(model, metadata, rank):
    layout = metadata.physical_to_logical_map_cpu.tolist()
    validate_layout(layout, 8)
    verified = set()
    for layer in model.modules():
        receipts = getattr(layer, "_v2_replica_loads", None)
        if receipts is None:
            continue
        index = layer.layer_id
        if not 0 <= index < len(layout) or index in verified:
            raise ValueError(f"Unexpected replica-layer identity {index}")
        for name, shards in SHARDS.items():
            if getattr(layer, name).shape[0] != 34:
                raise ValueError(f"Layer {index} {name} needs 34 local experts")
            for local, logical in enumerate(layout[index][rank * 34 : (rank + 1) * 34]):
                for shard in shards:
                    if receipts.get((local, name, shard)) != logical:
                        raise ValueError(f"Layer {index} rank {rank} slot {local} needs expert {logical} {name}/{shard}")
        verified.add(index)
    if verified != set(range(len(layout))):
        raise ValueError(f"Missing replica weight loads for layers {sorted(set(range(len(layout))) - verified)}")
