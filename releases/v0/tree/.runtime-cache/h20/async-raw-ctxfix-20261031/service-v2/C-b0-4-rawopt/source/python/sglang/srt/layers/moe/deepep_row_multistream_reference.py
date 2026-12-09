"""CPU contracts for the default-off shared-context slot executor."""
import os

SCRATCH_FIELDS = ('x', 'scales_storage', 'gate', 'down', 'down_scales_storage', 'result')
SCRATCH_VIEWS = ('scales', 'down_scales')
DESCRIPTOR_FIELDS = ('starts', 'counts', 'destinations', 'psum', 'retire_totals', 'retire_known')


def slot_streams(value=None):
    value = os.getenv('SGLANG_DEEPEP_STREAMING_ROW_SLOT_STREAMS', '1') if value is None else value
    if value not in ('1', '2', '4'):
        raise ValueError('ROW_SLOT_STREAMS must be 1, 2 or 4')
    return int(value)


def slot_contexts(policy, streams, num_sources=8):
    if streams not in (2, 4) or policy not in ('fixed2', 'waterfill'):
        raise ValueError('shared contexts require 2/4 streams and a known policy')
    if policy == 'fixed2' and streams != 4:
        raise ValueError('multistream fixed2 requires four independent pair contexts')
    return tuple(k % streams for k in range(num_sources // 2 if policy == 'fixed2' else num_sources))


def scratch_bytes(rows, hidden=4096, intermediate=2048):
    if rows <= 0 or rows % 64 or (hidden, intermediate) != (4096, 2048):
        raise ValueError('BM64 H4096/I2048 scratch required')
    return rows * (hidden + hidden // 128 * 4 + 2 * intermediate * 2 +
                   intermediate + intermediate // 128 * 4 + hidden * 2)
