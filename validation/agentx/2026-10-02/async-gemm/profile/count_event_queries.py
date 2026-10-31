#!/usr/bin/env python3
"""Count expert-scoped CUDA queries; their callers and wait times are unresolved."""
import argparse
import ast
import bisect
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3


def count(path):
    db = sqlite3.connect(f'file:{path.resolve()}?mode=ro', uri=True)
    strings = dict(db.execute('select id,value from StringIds'))
    embeds, modules = defaultdict(list), defaultdict(list)
    for start, end, tid, text in db.execute(
        'select n.start,n.end,n.globalTid,coalesce(n.text,s.value) from NVTX_EVENTS n '
        'left join StringIds s on n.textId=s.id where n.end is not null'):
        if not text or not text.startswith("{'Module':"):
            continue
        value = ast.literal_eval(text)
        pid = tid // 2**24 * 2**24
        if value['Module'] == 'model.model.embed_tokens':
            embeds[pid].append(start)
        if value['Module'].endswith('.mlp.experts'):
            modules[pid].append((start, end))
    for rows in (*embeds.values(), *modules.values()):
        rows.sort()
    forwards = min(map(len, embeds.values())) - 1
    assert len(embeds) == 8 and forwards == 7
    starts = {pid: [a for a, z in rows] for pid, rows in modules.items()}
    calls = Counter()
    for start, end, tid, name in db.execute(
        'select start,end,globalTid,nameId from CUPTI_ACTIVITY_KIND_RUNTIME'):
        pid = tid // 2**24 * 2**24
        if pid not in embeds:
            continue
        frame = bisect.bisect_right(embeds[pid], start) - 1
        module = bisect.bisect_right(starts[pid], start) - 1
        if (1 <= frame < forwards and module >= 0
                and start < modules[pid][module][1] and 'EventQuery' in strings[name]):
            calls[strings[name]] += 1
    db.close()
    return {'steady_forwards': forwards - 1,
            'scope': 'All CUDA runtime EventQuery calls within expert CPU NVTX modules; '
                     'not exclusively readiness queries, no time attribution.',
            'calls': dict(calls),
            'mean_calls_per_expert_layer_rank': sum(calls.values()) / ((forwards - 1) * 43 * 8)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('async_trace', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    args.output.write_text(json.dumps({'baseline16': count(args.baseline),
                                     'async78': count(args.async_trace)}, indent=2) + '\n')
