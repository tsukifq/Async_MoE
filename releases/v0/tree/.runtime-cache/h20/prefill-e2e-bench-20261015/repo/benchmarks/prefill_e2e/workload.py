"""Freeze a session-level prefill workload: sample roots, render exact tokens, order the stream.

Sources
* ``agentx``: the reconstructed AgentX conversations (aiperf mmap cache). A root
  is one main trace plus its subagent and auxiliary conversations; spawn and
  join edges become request dependencies. Text is synthetic (hash-block
  collages), so prefix structure, lengths and branching are real while expert
  routing statistics are not.
* ``sessions``: R1/R2/R3 files written by ``tools/prepare_real_load_sessions.py``;
  each session is one chain of real text.

Every request is a full prompt (recorded history, never generated output) sent
to ``/generate`` as ``input_ids`` with one output token. Tokens are rendered
once here so that both arms, all policies and all RPS points replay identical
bytes.
"""
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from benchmarks.prefill_e2e.sequence import build_sequence

ROOT = Path(__file__).resolve().parents[2]
AGENTX_CACHE = Path('/home/o_qinjin/Async_MoE/.runtime-cache/agentx/mmap-cache/7f2233f821f1c8bc28acd83672ea963b')
MODEL = Path('/home/o_qinjin/models/DeepSeek-V4-Flash-FP8')
ENCODER = Path('/home/o_qinjin/Async_MoE/.runtime-cache/agentx/public-sglang/python/sglang/srt/entrypoints/openai/encoding_dsv4.py')


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(1 << 23):
            h.update(block)
    return h.hexdigest()


def score(key, seed):
    return int(hashlib.sha256(f'{seed}/{key}'.encode()).hexdigest(), 16)


def stratified(features, count, seed):
    """Proportional stratified sample by context tercile x subagent presence."""
    if count > len(features):
        raise ValueError(f'Requested {count} roots from {len(features)}')
    contexts = sorted(f['context_proxy'] for f in features.values())
    cut = [contexts[len(contexts)//3], contexts[2*len(contexts)//3]]
    strata = {}
    for key, f in features.items():
        tercile = sum(f['context_proxy'] >= c for c in cut)
        strata.setdefault((tercile, f['subagent_requests'] > 0), []).append(key)
    total = len(features)
    quota = {s: count*len(v)//total for s, v in strata.items()}
    # Largest remainder, ties broken by stratum key for determinism.
    rest = sorted(strata, key=lambda s: (-(count*len(strata[s]) % total), s))
    for s in rest[:count-sum(quota.values())]:
        quota[s] += 1
    chosen = []
    for s in sorted(strata):
        chosen += sorted(strata[s], key=lambda k: score(k, seed))[:quota[s]]
    return sorted(chosen), {f'{t}/{"sub" if sub else "flat"}': dict(population=len(v), chosen=quota[(t, sub)])
                            for (t, sub), v in sorted(strata.items())}


# ----------------------------------------------------------------------------- AgentX

def agentx_roots(cache):
    manifest = json.loads((cache/'manifest.json').read_text())
    meta = json.loads(manifest['dataset_metadata_json'])
    roots = {}
    for c in meta['conversations']:
        root = c['conversation_id'] if c['is_root'] else c['parent_conversation_id']
        roots.setdefault(root, []).append(c)
    for root, convs in roots.items():
        if sum(c['is_root'] for c in convs) != 1 or any(c['agent_depth'] > 1 for c in convs):
            raise ValueError(f'Unexpected AgentX nesting under {root}')
    return roots


def turn_key(conv_id, i, turn):
    inner = turn['source_inner_idx']
    return (turn['source_outer_idx'], -1 if inner is None else inner, conv_id, i)


def agentx_plan(convs, loaded, per_root):
    """Requests of one root in trace order, truncated to a dependency-closed prefix.

    A request is formed at every turn whose accumulated history does not end
    with an assistant message (same rule as the earlier prefill subsets).
    """
    root = next(c for c in convs if c['is_root'])
    branch_children = {b['branch_id']: b['child_conversation_ids'] or [] for b in loaded[root['conversation_id']]['branches']}
    items, last_request = [], {}
    for c in convs:
        cid = c['conversation_id']
        last_role = None
        for i, turn in enumerate(loaded[cid]['turns']):
            if turn['raw_messages'] is None:
                raise ValueError('AgentX turn without source-loaded messages')
            if turn.get('reset_context'):
                last_role = None
            delta = raw_list(turn['raw_messages'])
            if delta:
                last_role = delta[-1]['role']
            is_request = last_role is not None and last_role != 'assistant'
            items.append(dict(conv=cid, turn=i, key=turn_key(cid, i, turn), request=is_request,
                              branch_ids=turn.get('branch_ids') or [],
                              joins=[p['branch_id'] for p in turn.get('prerequisites') or [] if p['kind'] == 'spawn_join'],
                              kind=turn['source_kind']))
    items.sort(key=lambda x: x['key'])
    child_parent = {}
    requests = []
    for x in items:
        cid = x['conv']
        if x['request']:
            rid = f'{cid}#{x["turn"]}'
            deps = []
            if cid in last_request:
                deps.append(last_request[cid])
            elif cid in child_parent and child_parent[cid]:
                deps.append(child_parent[cid])
            for branch in x['joins']:
                deps += [last_request[ch] for ch in branch_children.get(branch, []) if ch in last_request]
            requests.append(dict(id=rid, root=root['conversation_id'], chain=cid, conv=cid, turn=x['turn'],
                                 kind=x['kind'], deps=list(dict.fromkeys(deps))))
            last_request[cid] = rid
        for branch in x['branch_ids']:
            for ch in branch_children.get(branch, []):
                # A child starts after the latest request of its parent at or before the spawn.
                child_parent[ch] = last_request.get(cid)
    kept = requests[:per_root]
    ids = {r['id'] for r in kept}
    # Trace order already places dependencies first; assert instead of repairing.
    for r in kept:
        missing = [d for d in r['deps'] if d not in ids]
        if missing:
            raise ValueError(f'Trace order is not dependency-closed at {r["id"]}: {missing}')
    return kept, len(requests)


def raw_list(value):
    return json.loads(value) if isinstance(value, str) else (value or [])


def agentx_features(convs, per_root):
    """Metadata-only stratification features over the first ``per_root`` turns in trace order.

    ``context_proxy`` is the largest prompt in 64-token source blocks (source
    tokenizer, not DSV4); the exact DSV4 sizes are recorded after rendering.
    """
    turns = sorted((turn_key(c['conversation_id'], i, t), t) for c in convs for i, t in enumerate(c['turns']))
    head = [t for _, t in turns[:per_root]]
    blocks = [t['theoretical_prefix_cache_total_blocks'] for t in head]
    hits = [t['theoretical_prefix_cache_hit_blocks'] for t in head]
    return dict(turns=len(head), turns_untruncated=len(turns), context_proxy=max(blocks),
                theoretical_hit_ratio=sum(hits)/max(1, sum(blocks)),
                subagent_requests=sum(t['source_kind'] != 'weka_main' for t in head))


def load_conversations(cache, conv_ids):
    index = json.loads((cache/'index.dat').read_text())['offsets']
    out = {}
    with (cache/'dataset.dat').open('rb') as f:
        for cid in conv_ids:
            o = index[cid]
            f.seek(o['offset'])
            out[cid] = json.loads(f.read(o['size']))
    return out


# ----------------------------------------------------------------------------- rendering

_RENDERER = None


def _renderer(model, encoder):
    global _RENDERER
    if _RENDERER is None:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        sys.path.insert(0, str(ROOT/'tools'))
        from real_load_sessions import Renderer
        _RENDERER = Renderer(model, encoder)
    return _RENDERER


def agentx_messages(turns, upto):
    """Recorded history up to ``upto`` (deltas and context resets), never generated text."""
    history = []
    for turn in turns[:upto+1]:
        if turn.get('reset_context'):
            history = []
        history = history + raw_list(turn['raw_messages'])
    messages = copy.deepcopy(history)
    if messages[0]['role'] != 'system':
        messages.insert(0, dict(role='system', content=''))
    tools = raw_list(turns[upto].get('raw_tools'))
    if tools:
        messages[0]['tools'] = tools
    return messages


def render_chains(job):
    """Render one root's chains in order; return token arrays keyed by request id."""
    model, encoder, chains, cap = job
    renderer = _renderer(model, encoder)
    out, dropped = {}, []
    for requests in chains:
        previous = None
        for n, (rid, messages) in enumerate(requests):
            text, ids = renderer.render_incremental(messages, previous, verify=n % 8 == 0)
            if len(ids)+1 > cap:
                # Over the context cap: this request and the rest of its chain leave.
                dropped += [r for r, _ in requests[n:]]
                break
            out[rid] = np.asarray(ids, dtype=np.int32)
            previous = (text, ids)
    return out, dropped


def close_over(requests, dropped):
    """Drop requests whose dependencies were dropped, transitively."""
    gone = set(dropped)
    kept = []
    for r in requests:  # requests are in dependency order
        if r['id'] in gone or any(d in gone for d in r['deps']):
            gone.add(r['id'])
        else:
            kept.append(r)
    return kept, sorted(gone)


def lcp(a, b):
    n = min(len(a), len(b))
    if not n:
        return 0
    diff = np.flatnonzero(a[:n] != b[:n])
    return int(diff[0]) if diff.size else n


def build(args):
    out = Path(args.output)
    if out.exists():
        raise ValueError(f'{out} exists; workloads are immutable')
    jobs, plans, receipt = [], {}, {}
    if args.source == 'agentx':
        cache = Path(args.agentx_cache)
        roots = agentx_roots(cache)
        # Stratify on metadata only; message payloads are read for chosen roots.
        features = {root: agentx_features(convs, args.per_root) for root, convs in roots.items()}
        chosen, strata = stratified(features, args.roots, args.seed)
        for root in chosen:
            convs = roots[root]
            loaded = load_conversations(cache, [c['conversation_id'] for c in convs])
            plan, total = agentx_plan(convs, loaded, args.per_root)
            plans[root] = (plan, loaded)
            features[root].update(requests=len(plan), requests_untruncated=total)
            chains = {}
            for r in plan:
                messages = agentx_messages(loaded[r['conv']]['turns'], r['turn'])
                chains.setdefault(r['chain'], []).append((r['id'], messages))
            jobs.append((str(args.model), str(args.encoder), list(chains.values()), args.context_cap))
        receipt.update(source='agentx', cache=str(cache), cache_manifest_sha256=sha256_file(cache/'manifest.json'),
                       roots_population=len(features), strata=strata,
                       dependency_rule='chain predecessor; subagent first request after the latest parent request at or before the spawn; join after the last request of each joined child')
    else:
        sys.path.insert(0, str(ROOT/'tools'))
        from real_load_sessions import json_lines
        sessions = list(json_lines(args.sessions))
        features = {}
        by_id = {}
        for s in sessions:
            turns = s['turns'][:args.per_root]
            plan = [dict(id=f'{s["id"]}#{i}', root=s['id'], chain=s['id'], conv=s['id'], turn=i,
                         kind=s.get('origin_load', s['load']), deps=[f'{s["id"]}#{i-1}'] if i else [])
                    for i in range(len(turns))]
            plans[s['id']] = (plan, s)
            features[s['id']] = dict(requests=len(plan), requests_untruncated=len(s['turns']),
                                     context_proxy=max(t['prompt_tokens'] for t in turns), subagent_requests=0,
                                     theoretical_hit_ratio=1-sum(t['expected_new_tokens'] for t in turns)/max(1, sum(t['prompt_tokens'] for t in turns)))
            by_id[s['id']] = s
        chosen, strata = stratified(features, args.roots, args.seed)
        for root in chosen:
            plan, s = plans[root]
            chain = [(r['id'], s['messages'][:s['turns'][r['turn']]['message_count']]) for r in plan]
            jobs.append((str(args.model), str(args.encoder), [chain], args.context_cap))
        receipt.update(source='sessions', sessions=str(Path(args.sessions).resolve()),
                       sessions_sha256=sha256_file(args.sessions), roots_population=len(features), strata=strata)
    tokens, dropped = {}, []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (part, gone) in enumerate(pool.map(render_chains, jobs)):
            tokens.update(part)
            dropped += gone
            if (i+1) % 8 == 0:
                print('RENDERED_ROOTS', i+1, len(jobs), flush=True)
    requests = [r for root in chosen for r in plans[root][0]]
    requests, removed = close_over(requests, dropped)
    if not requests:
        raise ValueError('No request survived the context cap')
    out.mkdir(parents=True)
    offset = 0
    with (out/'tokens.bin').open('wb') as f:
        for r in requests:
            ids = tokens[r['id']]
            best = max((lcp(tokens[d], ids) for d in r['deps']), default=0)
            r.update(prompt_tokens=int(ids.size), token_offset=offset, token_sha256=sha256_bytes(ids.tobytes()),
                     dependency_lcp_tokens=best, expected_new_tokens=int(ids.size)-best)
            f.write(ids.tobytes())
            offset += int(ids.size)
    stats = write_order(out, requests, active=args.active, min_gap=args.min_gap, seed=args.seed)
    stats.update(roots=len(chosen), dropped_over_context_cap=len(removed))
    renderer = _renderer(str(args.model), str(args.encoder)).receipt
    manifest = dict(schema='prefill-e2e-workload-v1', name=out.name, seed=args.seed, roots=args.roots,
                    per_root=args.per_root, context_cap=args.context_cap, active=args.active, min_gap=args.min_gap,
                    renderer=renderer, selection=receipt, chosen_roots={k: features[k] for k in chosen},
                    stats=stats, removed_requests=removed,
                    files={n: sha256_file(out/n) for n in ('tokens.bin', 'requests.jsonl', 'sequence.json')},
                    tool_sha256=tool_sha256(),
                    scope='Prefill requests only (max_new_tokens=1). Recorded history is replayed as input; '
                          'the frozen order is identical at every RPS, policy and arm.')
    (out/'workload.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1)+'\n')
    return manifest


def tool_sha256():
    return {p.name: sha256_file(p) for p in (Path(__file__), Path(__file__).with_name('sequence.py'))}


FIELDS = ('id', 'root', 'chain', 'turn', 'kind', 'deps', 'prompt_tokens', 'token_offset', 'token_sha256',
          'dependency_lcp_tokens', 'expected_new_tokens')


def write_order(out, requests, *, active, min_gap, seed):
    """Freeze the request order; ``requests`` must list each chain in dependency order."""
    if min_gap % 8 == 0:
        # Gaps cluster just above min_gap; a multiple of 8 lifts the share of
        # chain successors that round-robin puts on the same DP (16 -> 0.16, 24 -> 0.20).
        print(f'WARNING min_gap={min_gap} is a multiple of the DP size', flush=True)
    sequence = build_sequence(requests, active=active, min_gap=min_gap, seed=seed)
    by_id = {r['id']: r for r in requests}
    with (out/'requests.jsonl').open('w') as f:
        for k, rid in enumerate(sequence['order']):
            f.write(json.dumps(dict(sequence=k, **{key: by_id[rid][key] for key in FIELDS}), ensure_ascii=False)+'\n')
    (out/'sequence.json').write_text(json.dumps({k: v for k, v in sequence.items() if k != 'gaps'}, indent=1)+'\n')
    prompt = np.array([r['prompt_tokens'] for r in requests])
    new = np.array([r['expected_new_tokens'] for r in requests])
    return dict(requests=len(requests), chains=len({r['chain'] for r in requests}),
                total_prompt_tokens=int(prompt.sum()), total_expected_new_tokens=int(new.sum()),
                theoretical_hit_ratio=float(1-new.sum()/prompt.sum()),
                prompt_tokens_quantiles={q: int(np.quantile(prompt, q)) for q in (0, .1, .5, .9, .99, 1)},
                expected_new_tokens_quantiles={q: int(np.quantile(new, q)) for q in (0, .1, .5, .9, .99, 1)},
                sequence_gap_shortfalls_total=len(sequence['violations']),
                sequence_gap_shortfalls_in_window=sequence['window_violations'],
                sequence_min_dependency_gap_in_window=sequence['min_dependency_gap_in_window'],
                round_robin_same_rank_fraction=sequence['round_robin_same_rank_fraction'],
                window=sequence['window'])


def resequence(source, output, *, active, min_gap, seed):
    """New frozen order over the same rendered tokens (hard-linked); records the lineage."""
    source, out = Path(source), Path(output)
    if out.exists():
        raise ValueError(f'{out} exists; workloads are immutable')
    old = Workload(source)
    out.mkdir(parents=True)
    os.link(source/'tokens.bin', out/'tokens.bin')
    # Chain order is turn order: chains never interleave their own turns.
    requests = sorted(old.requests, key=lambda r: (r['chain'], r['turn']))
    stats = write_order(out, requests, active=active, min_gap=min_gap, seed=seed)
    manifest = dict(old.manifest, name=out.name, active=active, min_gap=min_gap, seed=seed,
                    stats=dict(old.manifest['stats'], **stats), resequenced_from=dict(path=str(source.resolve()),
                    workload_sha256=sha256_file(source/'workload.json')), tool_sha256=tool_sha256(),
                    files={n: (old.manifest['files']['tokens.bin'] if n == 'tokens.bin' else sha256_file(out/n))
                           for n in ('tokens.bin', 'requests.jsonl', 'sequence.json')})
    (out/'workload.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1)+'\n')
    return manifest


class Workload:
    """Read side used by the client: frozen order plus a token memmap."""

    def __init__(self, path, *, window_end=None):
        self.path = Path(path)
        self.manifest = json.loads((self.path/'workload.json').read_text())
        for name, digest in self.manifest['files'].items():
            if name != 'tokens.bin' and sha256_file(self.path/name) != digest:
                raise ValueError(f'Workload file changed: {name}')
        self.requests = [json.loads(line) for line in (self.path/'requests.jsonl').read_text().splitlines()]
        self.tokens = np.memmap(self.path/'tokens.bin', dtype=np.int32, mode='r')
        self.original_window = list(self.manifest['stats']['window'])
        self.window = self.original_window[:]
        if window_end is not None:
            if (type(window_end) is not int or
                    not self.window[0] < window_end <= self.window[1]):
                raise ValueError('window_end must shorten the original nonempty measurement window')
            self.window[1] = window_end

    def window_receipt(self):
        """Describe the runtime view; never rewrite workload or arrival files."""
        def profile(window):
            rows = [r for r in self.requests if window[0] <= r['sequence'] < window[1]]
            prompt = sum(r['prompt_tokens'] for r in rows)
            return dict(requests=len(rows), roots=len({r['root'] for r in rows}),
                        prompt_tokens_median=float(np.median([r['prompt_tokens'] for r in rows])),
                        theoretical_hit_ratio=1-sum(r['expected_new_tokens'] for r in rows)/prompt)
        actual, original = profile(self.window), profile(self.original_window)
        return dict(actual=self.window[:], original=self.original_window[:],
                    overridden=self.window != self.original_window,
                    dispatched_prefix_requests=self.window[1], measured=actual, full_window=original,
                    prompt_median_over_full=actual['prompt_tokens_median']/original['prompt_tokens_median'])

    def input_ids(self, r):
        ids = self.tokens[r['token_offset']:r['token_offset']+r['prompt_tokens']]
        if sha256_bytes(ids.tobytes()) != r['token_sha256']:
            raise ValueError(f'Token bytes changed for {r["id"]}')
        return ids.tolist()
