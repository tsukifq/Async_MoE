# Forward expert-row capture (M1 diagnostic)

Default off. Add this directory to `PYTHONPATH` and set `ASYNCEP_EXPERT_ROWS_DIR`
to enable. This frozen adapter targets SGLang `08354b72820d` (DeepSeek V4,
DP8 + EP8, 43 layers, 256 experts, top-6); it is not a generic profiler.

The recorder uses Triton histograms of valid local top-k IDs, a 64-slot
preallocated CUDA/pinned ring, asynchronous D2H and a background gzip writer. Counts use base64 little-endian int32 bytes
(shape43×256), decoded by the analyzer without rounding or truncation.
Inactive sources log a constant zero histogram without launching GPU work;
active forwards must overwrite all43 rows before D2H, otherwise fail.
First three HashTopK layers are included. Padding is excluded. There is no
forward host wait or per-forward collective. Exhaustion and writer failures
are fatal, never silent drops. Memory per rank is 2,818,048 bytes on device
and the same amount pinned on host, plus events and CPU metadata.

MQALayer completion CUDA events measure source arrivals. Startup/end IPC
calibration uses a separate Gloo group and independent CUDA streams; the
end calibration is triggered by the final `/server_info` query after the
workload. It must be called on all eight ranks. This is control-path work,
not a per-forward barrier. Analyze both endpoints to correct device clock
rate differences; unresolved near ties remain marked, not exact rankings.
Keep measured runs free of intermediate `/server_info` calls after forward64,
since that would move the end calibration into the workload.

The completed-event elapsed-time reader (`elapsed_time.cpp`) is loaded through
`ctypes.CDLL`, which releases the Python GIL once for all layer reads. It calls
`cudaEventElapsedTime` only after the D2H completion event is ready; no host GPU
synchronize is added. Its 0/21/43-event outputs were exactly equal to PyTorch.
The runner builds this small library in the CUDA13 runtime cache before starting
the service and sets `ASYNCEP_EXPERT_ELAPSED_LIBRARY`. It is default-off along
with the recorder and does not modify model kernels or outputs.

Before stopping the owned container, wait until all ranks have
`written_forwards == forward_ct`, all64 slots free, no errors, and eight
`clock-dp*.json` reports. A process killed before this handshake is invalid.
Every gzip member is complete, so a terminated service does not lose a footer.

Use `tools/run_expert_row_capture.py --root PROJECT --arm on --run-id UNIQUE`
(and a different ID for `off`) with the frozen formal runtime cache available.
Use `tools/analyze_expert_row_capture.py` for the row-total checks, cost-table
predictions, owner skew, temporal correlation and early-source row volume.
All timings are diagnostic; a single on/off cohort is an overhead screen,
not an end-to-end performance claim.
