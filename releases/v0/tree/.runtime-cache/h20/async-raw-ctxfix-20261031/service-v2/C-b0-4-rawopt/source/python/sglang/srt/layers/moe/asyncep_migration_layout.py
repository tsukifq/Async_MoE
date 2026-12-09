"""Fixed EP8 replica layout. CPU policy helpers; no CUDA import or runtime sync."""
WORLD = 8
LOCAL = 32
SLOTS = 3
PHYSICAL_LOCAL = LOCAL + SLOTS


def owner_map():
    return [e // LOCAL * PHYSICAL_LOCAL + e % LOCAL for e in range(WORLD * LOCAL)]


def physical_layout():
    # Placeholder weights are local experts 0..2; slots are unrouted until filled.
    return [r * LOCAL + e for r in range(WORLD) for e in list(range(LOCAL)) + list(range(SLOTS))]
