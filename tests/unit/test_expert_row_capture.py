import base64
import importlib.util
from pathlib import Path
import queue
import numpy as np
import pytest
from tools.analyze_expert_row_capture import decode_expert_rows


def test_binary_histogram_preserves_all_layers_large_counts_and_zero_experts():
    rows=np.zeros((43,256),dtype='<i4');rows[0,0]=24576;rows[42,255]=17700
    encoded={'expert_rows_encoding':{'dtype':'<i4','shape':[43,256]},'expert_rows_b64':base64.b64encode(rows.tobytes()).decode()}
    assert np.array_equal(decode_expert_rows(encoded),decode_expert_rows({'expert_rows':rows.tolist()}))


def test_truncated_binary_histogram_is_rejected():
    with pytest.raises(ValueError,match='Truncated'):
        decode_expert_rows({'expert_rows_encoding':{'dtype':'<i4','shape':[43,256]},'expert_rows_b64':base64.b64encode(b'\0'*4).decode()})


def recorder_without_gpu():
    path=Path(__file__).resolve().parents[2]/'benchmarks/hooks/expert_rows/sitecustomize.py'
    spec=importlib.util.spec_from_file_location('expert_capture_hook',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    recorder=module.Recorder.__new__(module.Recorder);recorder.pending=queue.SimpleQueue()
    return recorder


def test_inactive_owner_logs_zero_without_gpu_events_or_copies():
    recorder=recorder_without_gpu();meta={'slot':0,'mode':'IDLE','layers':[]}
    recorder.finish(meta,None)
    assert recorder.pending.get_nowait() is meta


def test_slot_reuse_rejects_partial_active_histogram_before_d2h():
    recorder=recorder_without_gpu()
    with pytest.raises(ValueError,match='overwrite every'):
        recorder.finish({'slot':0,'mode':'EXTEND','layers':list(range(42))},None)
