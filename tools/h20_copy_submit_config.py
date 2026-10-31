"""Shared opt-in copy/readiness treatment for isolated H20 service experiments."""
import hashlib
import json
from pathlib import Path


def add_arguments(parser):
    parser.add_argument("--source-wave-size", type=int, choices=(2, 4, 8), default=8,
                        help="H20 sources per async compute group; 8 preserves full-wave behavior")
    parser.add_argument("--direct-merged-x", action="store_true",
                        help="Publish counts early and copy FP8 X directly into the merged layout")
    parser.add_argument("--x-pack-rows", type=int, choices=(8, 16, 32, 64), default=8,
                        help="Rank-merged FP8 X pack row tile")
    parser.add_argument("--scale-pack", action="store_true", help="Use narrow column-major FP32 scale pack")
    parser.add_argument("--merged-return", action="store_true", help="Return directly from merged W2 output")
    parser.add_argument("--combine-return-blocks", type=int, choices=(1, 2, 4, 8),
                        help="Return CTA count per source; omitted uses the native QP-based default")
    parser.add_argument("--skip-streaming-bulk", action="store_true",
                        help="Omit unused bulk receive payload in exported-lane dispatch")
    parser.add_argument("--streaming-buffer-slots", type=int, choices=(0, 1, 2), default=0,
                        help="Bound and reuse packed dispatch storage; 0 preserves allocation per generation")
    parser.add_argument("--async-gemm", action="store_true",
                        help="Queue Hopper GEMMs behind each wave's GPU ingress events without host polling")
    parser.add_argument("--inbound-return-wait", action="store_true",
                        help="Gate full-wave source reduce on inbound returns; partial source waves always do this")
    parser.add_argument("--reduce-direct-store", action="store_true", help="Write source reduce output directly to global memory")
    parser.add_argument("--reduce-compact-slots", action="store_true", help="Bound source reduce slots by min(ranks, topk)")
    parser.add_argument("--combine-reduce-blocks", type=int, choices=(4, 8, 16, 32, 64), default=4,
                        help="Source-local streaming reduce CTA count")
    parser.add_argument("--copy-warps", type=int, choices=(2, 4, 8, 16), default=2)
    parser.add_argument("--copy-device-wait", action="store_true", help="Wait for payload publication before making the copy CTA resident")
    parser.add_argument("--deepep-overlay", type=Path, help="Isolated DeepEP runtime under the H20 cache, with build-manifest.json")


def validate_arguments(args, parser, arm):
    if arm == "public" and (args.copy_warps != 2 or args.copy_device_wait or args.deepep_overlay
                            or args.combine_reduce_blocks != 4 or args.async_gemm
                            or args.skip_streaming_bulk or args.streaming_buffer_slots
                            or getattr(args, "scale_pack", False) or getattr(args, "merged_return", False)
                            or getattr(args, "combine_return_blocks", None)
                            or getattr(args, "reduce_direct_store", False)
                            or getattr(args, "reduce_compact_slots", False)
                            or getattr(args, "x_pack_rows", 8) != 8
                            or getattr(args, "direct_merged_x", False)
                            or getattr(args, "source_wave_size", 8) != 8
                            or getattr(args, "inbound_return_wait", False)):
        parser.error("Copy and readiness settings apply only to asyncep")
    if (args.copy_warps != 2 or args.copy_device_wait or args.skip_streaming_bulk
            or args.streaming_buffer_slots or getattr(args, "merged_return", False)
            or getattr(args, "reduce_direct_store", False) or getattr(args, "reduce_compact_slots", False)
            or args.combine_reduce_blocks > 16 or getattr(args, "direct_merged_x", False)) and args.deepep_overlay is None:
        parser.error("Copy/buffer tuning requires a qualified DeepEP overlay")
    if getattr(args, "direct_merged_x", False) and getattr(args, "merged_return", False):
        parser.error("Direct merged X currently requires ordinary return")
    if getattr(args, "inbound_return_wait", False):
        if not args.async_gemm or args.deepep_overlay is None:
            parser.error("Inbound return waits require --async-gemm and a qualified DeepEP overlay")
        if getattr(args, "direct_merged_x", False) or getattr(args, "merged_return", False):
            parser.error("Inbound return waits currently require ordinary input and return")
    if getattr(args, "source_wave_size", 8) != 8:
        if not args.async_gemm or args.deepep_overlay is None:
            parser.error("Partial source waves require --async-gemm and a qualified DeepEP overlay")
        if getattr(args, "direct_merged_x", False) or getattr(args, "merged_return", False):
            parser.error("Partial source waves require ordinary input and return")
        if getattr(args, "gemm_m_hint", "off") != "off":
            parser.error("Partial source waves currently require --gemm-m-hint off")


def configure(command, args, *, arm, cache, image):
    command = list(command)
    if arm != "asyncep":
        return command, None
    manifest = None
    if args.deepep_overlay:
        overlay = args.deepep_overlay.resolve()
        relative = overlay.relative_to(cache.resolve())
        manifest = json.loads((overlay / "build-manifest.json").read_text())
        if manifest.get("schema") != "h20-deepep-overlay-v1":
            raise ValueError("Unqualified DeepEP overlay")
        if args.copy_device_wait and "EP_STREAMING_COPY_DEVICE_WAIT" not in manifest.get("capabilities", []):
            raise ValueError("DeepEP overlay does not support copy device waits")
        for enabled, capability in ((args.skip_streaming_bulk, "EP_STREAMING_SKIP_BULK_ALLOC"),
                                    (args.streaming_buffer_slots, "EP_STREAMING_PACKED_BUFFER_SLOTS"),
                                    (getattr(args, "merged_return", False), "streaming_combine_return_merged"),
                                    (getattr(args, "reduce_direct_store", False) or args.combine_reduce_blocks > 16,
                                     "EP_STREAMING_REDUCE_DIRECT_STORE"),
                                    (getattr(args, "reduce_compact_slots", False), "EP_STREAMING_REDUCE_COMPACT_SLOTS"),
                                    (getattr(args, "direct_merged_x", False), "EP_STREAMING_DIRECT_MERGED_X"),
                                    (getattr(args, "source_wave_size", 8) != 8
                                     or getattr(args, "inbound_return_wait", False), "get_streaming_return_ready_seq")):
            if enabled and capability not in manifest.get("capabilities", []):
                raise ValueError("DeepEP overlay does not support " + capability)
        hashes = manifest["package_sha256"]
        if not any(name.startswith("_C.") and name.endswith(".so") for name in hashes):
            raise ValueError("DeepEP overlay extension checksum missing")
        package = overlay / "deps/deep_ep"
        for file, expected in hashes.items():
            path = (package / file).resolve()
            path.relative_to(package.resolve())
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("DeepEP overlay checksum mismatch: " + file)
        pythonpath = next(part for part in command if part.startswith("PYTHONPATH="))
        command[command.index(pythonpath)] = pythonpath.replace(":/runtime/deps", ":/cache/" + str(relative) + "/deps:/runtime/deps", 1)
    if getattr(args, "direct_merged_x", False):
        adapter = Path(__file__).resolve().parents[1] / "third_party/sglang/python/sglang/srt/layers/moe/deepep_streaming.py"
        if "x_is_rank_merged" not in adapter.read_text():
            raise ValueError("SGLang does not support the direct merged X layout")
    wave_size = getattr(args, "source_wave_size", 8)
    wave_env = next(part for part in command if part.startswith("SGLANG_DEEPEP_STREAMING_WAVE_SIZE="))
    command[command.index(wave_env)] = "SGLANG_DEEPEP_STREAMING_WAVE_SIZE=" + str(wave_size)
    index = command.index(image)
    command[index:index] = ["-e", "SGLANG_DEEPEP_STREAMING_HOPPER_SOURCE_WAVES=" + str(int(wave_size != 8))]
    index = command.index(image)
    command[index:index] = ["-e", "SGLANG_DEEPEP_STREAMING_HOPPER_INBOUND_RETURN_WAIT="
                            + str(int(getattr(args, "inbound_return_wait", False)))]
    index = command.index(image)
    command[index:index] = ["-e", "EP_STREAMING_COPY_NUM_WARPS=" + str(args.copy_warps),
                            "-e", "EP_STREAMING_DIRECT_MERGED_X=" + str(int(getattr(args, "direct_merged_x", False))),
                            "-e", "SGLANG_DEEPEP_STREAMING_X_PACK_ROWS=" + str(getattr(args, "x_pack_rows", 8)),
                            "-e", "EP_STREAMING_REDUCE_DIRECT_STORE=" + str(int(getattr(args, "reduce_direct_store", False))),
                            "-e", "EP_STREAMING_REDUCE_COMPACT_SLOTS=" + str(int(getattr(args, "reduce_compact_slots", False))),
                            "-e", "SGLANG_DEEPEP_STREAMING_SCALE_PACK=" + str(int(getattr(args, "scale_pack", False))),
                            "-e", "SGLANG_DEEPEP_STREAMING_MERGED_RETURN=" + str(int(getattr(args, "merged_return", False))),
                            "-e", "EP_STREAMING_SKIP_BULK_ALLOC=" + str(int(args.skip_streaming_bulk)),
                            "-e", "EP_STREAMING_PACKED_BUFFER_SLOTS=" + str(args.streaming_buffer_slots),
                            "-e", "EP_STREAMING_COPY_DEVICE_WAIT=" + str(int(args.copy_device_wait)),
                            "-e", "EP_STREAMING_COMBINE_REDUCE_BLOCKS=" + str(args.combine_reduce_blocks),
                            "-e", "SGLANG_DEEPEP_STREAMING_HOPPER_ASYNC_GEMM=" + str(int(args.async_gemm))]
    if getattr(args, "combine_return_blocks", None) is not None:
        index = command.index(image)
        command[index:index] = ["-e", "EP_STREAMING_COMBINE_RETURN_BLOCKS=" + str(args.combine_return_blocks)]
    return command, manifest
