#!/usr/bin/env python3
"""Replay fixed AgentX prompts and bounded Nsight capture windows."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".runtime-cache/agentx-prof"
URL = "http://127.0.0.1:31045"


def request(path, body=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=1800) as response:
        data = response.read()
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return data.decode()


def flush_cache(timeout_s=10):
    """Wait for asynchronous request cleanup, then require a successful reset."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return request("/flush_cache")
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            if error.code != 400 or "pending" not in detail.lower() or time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


def prepare_prompts():
    cache = ROOT / ".runtime-cache/agentx-subset/mmap-cache/dba2722a600d359ed6375f84a2f689c9"
    index = json.loads((cache / "index.dat").read_text())
    conversations = []
    with (cache / "dataset.dat").open("rb") as stream:
        for cid in index["conversation_ids"]:
            offset = index["offsets"][cid]
            stream.seek(offset["offset"])
            conversations.append(json.loads(stream.read(offset["size"])))
    roots = [c for c in conversations if c["is_root"]]
    initial = [{"messages": c["turns"][0]["raw_messages"], "source_trace_id": c["session_id"],
              "source_outer_idx": c["turns"][0]["source_outer_idx"]} for c in roots]
    short = [p for p in initial if sum(len(m.get("content", "")) for m in p["messages"]) < 10000]
    short.sort(key=lambda p: sum(len(m.get("content", "")) for m in p["messages"]), reverse=True)
    assert short
    while len(short) < 4:
        short.append(short[0])
    resets = [t for c in roots for t in c["turns"] if t["reset_context"]]
    long = max(resets, key=lambda t: sum(len(m.get("content", "")) for m in t["raw_messages"]))
    result = {"short": short, "long": {"messages": long["raw_messages"],
        "source_trace_id": long["source_trace_id"], "source_outer_idx": long["source_outer_idx"]},
        "scope": "AgentX first turns / full reset turn; fixed output budget for profiling, not corpus results"}
    BASE.mkdir(exist_ok=True)
    path = BASE / "prompts.json"
    data = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    path.write_text(data)
    print("prompt SHA256", hashlib.sha256(data.encode()).hexdigest(), flush=True)
    return result


def generate(prompts, output_tokens, first_token_callback=None):
    def one(prompt):
        body = {"model": "deepseek-v4-flash-fp8", "messages": prompt["messages"],
            "max_tokens": output_tokens, "temperature": 0, "ignore_eos": True,
            "reasoning_effort": "none", "stream": True,
            "stream_options": {"include_usage": True}}
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        start = time.perf_counter()
        timestamps, usage = [], None
        content, reasoning = [], []
        with opener.open(req, timeout=1800) as response:
            for line in response:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                payload = json.loads(line[6:])
                if payload.get("error"):
                    raise RuntimeError(payload["error"])
                if payload.get("usage"):
                    usage = payload["usage"]
                for choice in payload.get("choices", []):
                    delta = choice.get("delta", {})
                    content.append(delta.get("content") or "")
                    reasoning.append(delta.get("reasoning_content") or "")
                    if delta.get("content") or delta.get("reasoning_content"):
                        timestamps.append(time.perf_counter())
                        if len(timestamps) == 1 and first_token_callback is not None:
                            first_token_callback()
        elapsed = time.perf_counter() - start
        assert usage and usage["completion_tokens"] == output_tokens, usage
        return {"source_trace_id": prompt["source_trace_id"], "source_outer_idx": prompt["source_outer_idx"],
                "usage": usage, "elapsed_s": elapsed,
                "output_text_sha256": hashlib.sha256(json.dumps(
                    ["".join(content), "".join(reasoning)], ensure_ascii=False).encode()).hexdigest(),
                "output_text_characters": sum(map(len, content)) + sum(map(len, reasoning)),
                "ttft_s": timestamps[0] - start if timestamps else None,
                "decode_s": timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0,
                "mean_token_interval_ms": 1000 * (timestamps[-1] - timestamps[0]) / (output_tokens - 1)
                    if len(timestamps) > 1 and output_tokens > 1 else None}
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        return list(pool.map(one, prompts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("public", "asyncep"), required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--capture-offset", type=int, default=0)
    args = parser.parse_args()
    prompts = prepare_prompts() if not (BASE / "prompts.json").exists() else json.loads((BASE / "prompts.json").read_text())
    if args.prepare_only:
        return
    cases = [("short-b1", prompts["short"][:1], 64),
             ("short-b4", prompts["short"], 64),
             ("long-prefill-b1", [prompts["long"]], 1),
             ("long-decode-b1", [prompts["long"]], 64)]
    result = {"arm": args.arm, "cases": {}, "profile_steps": 8,
              "prompt_sha256": hashlib.sha256((BASE / "prompts.json").read_bytes()).hexdigest()}
    for capture, (name, data, output) in enumerate(cases, 1):
        def reset():
            request("/flush_cache")
        # Warm all kernels/shapes, then collect two unprofiled measurements.
        reset()
        generate(data, output)
        measured = []
        for _ in range(2):
            reset()
            measured.append(generate(data, output))
        reset()
        def start_profile():
            request("/start_profile", {"activities": ["CUDA_PROFILER"], "num_steps": 8,
                "output_dir": "/cache/agentx-prof/" + args.arm, "profile_id": name})
        decode_only = name == "long-decode-b1"
        if not decode_only:
            start_profile()
        captured = generate(data, output, start_profile if decode_only else None)
        # Each request exceeds eight forwards, so the server closes the
        # capture automatically. A subsequent stop returns an API error.
        result["cases"][name] = {"capture_order": capture,
            "capture_file": f"nsys.{capture + args.capture_offset}.nsys-rep",
            "capture_stage": "decode" if decode_only else "initial_forwards",
            "output_tokens": output,
            "cached_input": False, "unprofiled": measured, "captured": captured}
        (BASE / f"{args.arm}-cases.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(args.arm, name, json.dumps(measured), flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main()
