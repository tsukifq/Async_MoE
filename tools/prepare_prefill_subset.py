#!/usr/bin/env python3
"""Freeze a length-stratified, budget-bounded AgentX prefill request sample."""
import argparse
import collections
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.runtime-cache/agentx/mmap-cache/7f2233f821f1c8bc28acd83672ea963b'
MODEL = Path('/home/o_qinjin/models/DeepSeek-V4-Flash-FP8')


def extend_history(history, turn):
    """Replay recorded deltas, including pull-back resets; never generated text."""
    if turn['raw_messages'] is None:
        raise ValueError('Expected source-loaded raw messages')
    if turn.get('reset_context'):
        history = []
    return history + turn['raw_messages']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--candidates', type=int, default=256)
    p.add_argument('--requests', type=int, default=24)
    p.add_argument('--seed', type=int, default=20261002)
    p.add_argument('--max-input-tokens', type=int, default=131072)
    args = p.parse_args()
    if args.output.exists() or not 0 < args.requests <= args.candidates:
        p.error('Use a fresh output directory and requests <= candidates')
    from transformers import AutoTokenizer
    encoder_path = ROOT / 'third_party/sglang/python/sglang/srt/entrypoints/openai/encoding_dsv4.py'
    spec = importlib.util.spec_from_file_location('prefill_encoding_dsv4', encoder_path)
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
    manifest = json.loads((CACHE / 'manifest.json').read_text())
    metadata = json.loads(manifest['dataset_metadata_json'])
    index = json.loads((CACHE / 'index.dat').read_text())
    population = [(c['conversation_id'], i) for c in metadata['conversations']
                  for i in range(len(c['turns']))]
    rng = random.Random(args.seed)
    chosen = collections.defaultdict(set)
    for cid, i in rng.sample(population, args.candidates):
        chosen[cid].add(i)
    bins = collections.defaultdict(list)
    excluded = collections.Counter()
    with (CACHE / 'dataset.dat').open('rb') as stream:
        for cid, wanted in chosen.items():
            offset = index['offsets'][cid]
            stream.seek(offset['offset'])
            c = json.loads(stream.read(offset['size']))
            if c.get('system_message') or c.get('user_context_message'):
                raise ValueError('Shared system/context needs explicit wire rendering')
            history = []
            for i, turn in enumerate(c['turns']):
                history = extend_history(history, turn)
                if i not in wanted:
                    continue
                messages = copy.deepcopy(history)
                if not messages or messages[-1]['role'] == 'assistant':
                    excluded['empty_or_assistant_final'] += 1
                    continue
                if messages[0]['role'] != 'system':
                    messages.insert(0, {'role': 'system', 'content': ''})
                if turn.get('raw_tools'):
                    messages[0]['tools'] = turn['raw_tools']
                encoded = encoder.encode_messages(messages, thinking_mode='chat')
                count = len(tokenizer.encode(encoded))
                if count > args.max_input_tokens:
                    excluded['over_budget_token_limit'] += 1
                    continue
                tier = 'short' if count <= 8192 else 'medium' if count <= 32768 else 'long'
                body = {'model': 'deepseek-v4-flash-fp8', 'messages': history,
                        'max_tokens': 1, 'temperature': 0, 'ignore_eos': True,
                        'reasoning_effort': 'none', 'chat_template_kwargs': {'thinking': False},
                        'stream': True, 'stream_options': {'include_usage': True}}
                if turn.get('raw_tools'):
                    body['tools'] = turn['raw_tools']
                body_bytes = json.dumps(body, ensure_ascii=False).encode()
                item = {'id': f'{cid}:{i}', 'conversation_id': cid, 'turn_index': i,
                        'source_trace_id': turn['source_trace_id'],
                        'source_outer_idx': turn['source_outer_idx'],
                        'source_inner_idx': turn.get('source_inner_idx'),
                        'source_kind': turn['source_kind'], 'input_tokens': count,
                        'tier': tier, 'body_sha256': hashlib.sha256(body_bytes).hexdigest(),
                        'body': body}
                bins[tier].append(item)
    total = sum(map(len, bins.values()))
    if total < args.requests or set(bins) != {'short', 'medium', 'long'}:
        raise ValueError(f'Insufficient eligible tier coverage: {dict((k,len(v)) for k,v in bins.items())}')
    quotas = {k: max(1, int(args.requests * len(v) / total)) for k,v in bins.items()}
    while sum(quotas.values()) < args.requests:
        k = max(bins, key=lambda k: args.requests * len(bins[k]) / total - quotas[k])
        quotas[k] += 1
    while sum(quotas.values()) > args.requests:
        k = max((k for k in bins if quotas[k] > 1), key=lambda k: quotas[k] - args.requests * len(bins[k]) / total)
        quotas[k] -= 1
    selected = [x for k in sorted(bins) for x in rng.sample(bins[k], quotas[k])]
    rng.shuffle(selected)
    args.output.mkdir(parents=True)
    payload = args.output / 'requests.json'
    payload.write_text(json.dumps(selected, ensure_ascii=False) + '\n')
    result = {'schema': 'asyncep-agentx-prefill-subset-v1', 'seed': args.seed,
              'dataset_revision': '23f152f6f0f9399a85901b89a6458def0ef16729',
              'parent_source_sha256': '29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276',
              'cached_population_turns': len(population), 'uniform_candidate_count': args.candidates,
              'candidate_tier_counts': {k: len(v) for k,v in bins.items()},
              'selected_tier_counts': quotas, 'excluded_candidate_counts': dict(excluded),
              'max_input_tokens': args.max_input_tokens,
              'selection': 'Uniform turn candidate pool from all reconstructed sessions, then proportional actual-token tier quotas; fixed seed',
              'scope': 'Budget-bounded AgentX-derived prefill subset; empirical candidate-pool proportions, not full corpus proportions',
              'history': 'Recorded raw message deltas and reset_context; no generated responses',
              'encoder_sha256': hashlib.sha256(encoder_path.read_bytes()).hexdigest(),
              'tokenizer_files': {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                  for f in MODEL.glob('*token*') if f.is_file()},
              'payload_sha256': hashlib.sha256(payload.read_bytes()).hexdigest(),
              'requests': [{k:v for k,v in x.items() if k != 'body'} for x in selected]}
    (args.output / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('requests','tokenizer_files')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
