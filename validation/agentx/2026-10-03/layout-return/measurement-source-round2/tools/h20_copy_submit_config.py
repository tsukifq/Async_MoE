"""Shared opt-in copy/readiness treatment for isolated H20 service experiments."""
import hashlib
import json
from pathlib import Path


def add_arguments(parser):
    parser.add_argument("--scale-pack", action="store_true", help="Use narrow column-major FP32 scale pack")
    parser.add_argument("--merged-return", action="store_true", help="Return directly from merged W2 output")
    parser.add_argument("--combine-return-blocks", type=int, choices=(1, 2, 4, 8),
                        help="Return CTA count per source; omitted uses the native QP-based default")
    parser.add_argument("--skip-streaming-bulk", action="store_true",
                        help="Omit unused bulk receive payload in exported-lane dispatch")
    parser.add_argument("--streaming-buffer-slots", type=int, choices=(0, 1, 2), default=0,
                        help="Bound and reuse packed dispatch storage; 0 preserves allocation per generation")
    parser.add_argument("--async-gemm", action="store_true",
                        help="Queue Hopper full-wave GEMMs behind GPU ingress events without host polling")
    parser.add_argument("--combine-reduce-blocks", type=int, choices=(4, 8, 16), default=4,
                        help="Source-local streaming reduce CTA count")
    parser.add_argument("--copy-warps", type=int, choices=(2, 4, 8, 16), default=2)
    parser.add_argument("--copy-device-wait", action="store_true", help="Wait for payload publication before making the copy CTA resident")
    parser.add_argument("--deepep-overlay", type=Path, help="Isolated DeepEP runtime under the H20 cache, with build-manifest.json")


def validate_arguments(args, parser, arm):
    if arm == "public" and (args.copy_warps != 2 or args.copy_device_wait or args.deepep_overlay
                            or args.combine_reduce_blocks != 4 or args.async_gemm
                            or args.skip_streaming_bulk or args.streaming_buffer_slots
                            or getattr(args, "scale_pack", False) or getattr(args, "merged_return", False)
                            or getattr(args, "combine_return_blocks", None)):
        parser.error("Copy and readiness settings apply only to asyncep")
    if (args.copy_warps != 2 or args.copy_device_wait or args.skip_streaming_bulk
            or args.streaming_buffer_slots or getattr(args, "merged_return", False)) and args.deepep_overlay is None:
        parser.error("Copy/buffer tuning requires a qualified DeepEP overlay")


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
                                    (getattr(args, "merged_return", False), "streaming_combine_return_merged")):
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
    index = command.index(image)
    command[index:index] = ["-e", "EP_STREAMING_COPY_NUM_WARPS=" + str(args.copy_warps),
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
