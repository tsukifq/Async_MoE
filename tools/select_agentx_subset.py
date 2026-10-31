#!/usr/bin/env python3
"""Select inexpensive complete AgentX traces for a fixed iteration sample."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from audit_agentx import SOURCE_SHA256, REVISION, audit

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=4)
    args = parser.parse_args()
    reference = json.loads((ROOT / "validation/agentx/2026-10-01/dataset.json").read_text())
    assert reference["source_sha256"] == SOURCE_SHA256
    if not 1 <= args.roots <= len(reference["roots"]):
        parser.error("roots must be between 1 and 393")
    chosen = sorted(reference["roots"], key=lambda r: (r["output_tokens"], r["id"]))[:args.roots]
    ids = {r["id"] for r in chosen}
    args.output_directory.mkdir(parents=True, exist_ok=True)
    source_digest, subset_digest = hashlib.sha256(), hashlib.sha256()
    temporary = args.output_directory / "traces.jsonl.tmp"
    selected_ids = []
    with args.source.open("rb") as source, temporary.open("wb") as target:
        for line in source:
            source_digest.update(line)
            trace = json.loads(line)
            if trace["id"] in ids:
                target.write(line)
                subset_digest.update(line)
                selected_ids.append(trace["id"])
    assert source_digest.hexdigest() == SOURCE_SHA256
    assert set(selected_ids) == ids and len(selected_ids) == len(ids)
    source_file = args.output_directory / "traces.jsonl"
    temporary.replace(source_file)
    # The file-backed Weka loader requires one JSON object per .json file.
    replay = args.output_directory / "replay"
    replay.mkdir(exist_ok=True)
    assert not ({p.stem for p in replay.glob("*.json")} - ids), "unexpected replay traces"
    for line in source_file.open("rb"):
        (replay / (json.loads(line)["id"] + ".json")).write_bytes(line)
    manifest = {
        "dataset": reference["dataset"], "revision": REVISION,
        "scope": "fixed_complete_trace_subset", "source_file": source_file.name,
        "replay_directory": replay.name,
        "source_sha256": subset_digest.hexdigest(), "parent_source_sha256": SOURCE_SHA256,
        "selection": "lowest recorded output token cost, tie-break by root id; original bytes/order retained",
        "limitation": "Iteration sample biased toward inexpensive traces; not a representative full-corpus estimate",
        "selected_root_ids": selected_ids, "root_sessions": len(chosen), "roots": chosen,
    }
    for key in ("requests", "input_tokens", "output_tokens", "zero_output_requests"):
        manifest[key] = sum(r[key] for r in chosen)
    manifest["expected_wire_output_tokens"] = manifest["output_tokens"] + manifest["zero_output_requests"]
    audit(source_file, manifest=manifest)
    path = args.output_directory / "subset-manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "roots"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
