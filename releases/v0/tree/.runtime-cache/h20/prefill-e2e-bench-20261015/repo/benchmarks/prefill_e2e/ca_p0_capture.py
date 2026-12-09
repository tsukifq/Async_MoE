"""Public-path CUPTI qualification without inventing source routing histograms."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from benchmarks.prefill_e2e.ca_micro_forward import native_rows, shapes, summarize
from benchmarks.prefill_e2e.service import save

REPO = Path(__file__).resolve().parents[2]
BASE = REPO.parent.parent/'dynamic-pair-control-cost-20261012'
DIAGNOSTIC = BASE/'row-lean-slots-multistream-diagnostic-v1'
STAGE_TOOL = BASE/'p0-vs-l2-stage-capture-tools-v1/stages.py'


def read(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else Path(path).open()) as stream:
        return json.load(stream)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source_gate(arm, paths, tokens, rids, *, validator):
    if arm == 'P0':
        return dict(required=False, status='not_applicable', histogram_verified=False,
                    reason='public path does not emit source histograms; native/received/launch records are required')
    if arm != 'L2-4s':
        raise ValueError('unknown capture arm')
    return dict(validator(paths, tokens, rids), required=True, histogram_verified=True)


@lru_cache(maxsize=1)
def stage_tools():
    spec = importlib.util.spec_from_file_location('public_capture_stage_tools', STAGE_TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def request_contract(requests, *, trials=15):
    expected = {(s['name'], i, d) for s in shapes() for i in range(trials) for d in s['ranks']}
    observed = {(r['shape'], r['trial'], r['rank']) for r in requests}
    if len(requests) != len(expected) or observed != expected or len({r['rid'] for r in requests}) != len(requests):
        raise ValueError('capture shape/request set incomplete or duplicated')
    by_name = {s['name']: s for s in shapes()}
    for row in requests:
        s = by_name[row['shape']]
        if (row['prefix_tokens'] != s['context'] or row['cached_tokens'] != s['context'] or
                row['new_tokens'] != s['new'] or row['prompt_tokens'] != s['context']+s['new']):
            raise ValueError('capture prefix/new-token shape differs')
    return dict(passed=True, shapes=len(shapes()), trials_per_shape=trials,
                requests=len(requests), all_prefixes_hit_exactly=True)


def verify_historical_sources(root):
    """Retain the original freeze; only versioned host-controller edits may differ."""
    original = read(root.parents[3]/'CPU_READY.json')
    frozen = read(root/'source-before.json')['files']
    changed = []
    allowed = {REPO/'tools/run_ca_followups_20261021.py'}
    for name, expected in frozen.items():
        path = Path(name)
        current = sha(path)
        if current == expected:
            continue
        if path not in allowed:
            raise ValueError('historical runtime/input/analyzer source changed: '+name)
        content = subprocess.check_output(['git', '-C', str(REPO), 'show',
            original['commit']+':'+str(path.relative_to(REPO))])
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError('historical controller does not match its committed freeze')
        changed.append(dict(path=name, capture_SHA256=expected, current_SHA256=current,
                            captured_commit=original['commit'], kind='host controller only'))
    return dict(passed=True, original_source_before_unchanged=True,
                frozen_files=len(frozen), allowed_versioned_controller_changes=changed)


QUERY_APIS = {'cuDeviceGetAttribute','cudaGetDevice_v3020','cuDevicePrimaryCtxGetState',
    'cudaGetDeviceProperties_v12000','cuDeviceGet','cuDeviceGetName','cuDeviceTotalMem_v2',
    'cuDeviceGetUuid','cudaGetDeviceCount_v3020','cuModuleGetLoadingMode','cuDeviceGetCount'}


def query_only_parent(records, path):
    """A frontend's device queries are retained; unmarked GPU work is rejected."""
    if any(r['kind'] not in ('init','api','buffer','summary') for r in records):
        return None
    initial = [r for r in records if r['kind']=='init']
    summaries = [r for r in records if r['kind']=='summary']
    apis = [r for r in records if r['kind']=='api']
    if len(initial)!=1 or not summaries or not apis or any(r['name'] not in QUERY_APIS for r in apis):
        return None
    init, final = initial[0], summaries[-1]
    if (init.get('collector_version')!=5 or init.get('memset_abi')!=4 or init.get('kernel_abi')!=10 or
        init.get('state_callbacks') is not True or init.get('graph_buffer_bytes')!=128*1024*1024 or
        init.get('buffered_records') is not True or init.get('api_filter_version')!=1 or
        init.get('api_logging')!='all' or init.get('api_nonzero_returns_retained') is not True or
        type(init.get('cupti_version')) is not int or init.get('cupti_version',0)<=0 or
        init.get('cupti_version')!=init.get('header_version') or init.get('api_callbacks') is not False or
        init.get('api_activity') is not True):
        raise ValueError('query-only process collector ABI differs')
    if any(r.get('dropped',0) or r.get('errors',0) for r in records):
        raise ValueError('query-only process has dropped/error records')
    if {r['pid'] for r in records if 'pid' in r}!={init['pid']}:
        raise ValueError('query-only process lifetime differs')
    if (final['kernels']!=0 or final.get('memsets')!=0 or final['apis']!=len(apis) or
        final.get('api_seen')!=len(apis) or final.get('api_ignored')!=0 or
        any(not 0<r['start']<=r['end'] for r in apis)):
        raise ValueError('query-only process counters/timestamps differ')
    return dict(participating=False,pid=init['pid'],source=str(path),
        total_activity_counts=dict(Counter(r['kind'] for r in records)),
        readonly_API_queries=dict(Counter(r['name'] for r in apis)),
        reason='unmarked frontend: verified read-only device queries, zero GPU kernel/memset activity')


def raw_worker(task):
    path, capture_id = task
    sys.path[:0] = [str(DIAGNOSTIC/'profile_hook'), str(BASE/'repo/tools')]
    from activity_analysis import read_activity
    before = path.stat()
    cache = path.parent.parent/'derived-source-free-v1/raw-parts'/f'{path.stem}.json'
    identity = dict(bytes=before.st_size,mtime_ns=before.st_mtime_ns)
    if cache.exists():
        saved = read(cache)
        if saved['source_identity'] != identity or saved['capture_id'] != capture_id:
            raise ValueError('raw CUPTI changed after partial qualification')
        return saved['result']
    result = None
    if before.st_size < 1024*1024:
        result = query_only_parent([json.loads(line) for line in path.read_text().splitlines()],path)
    if result is None:
        result = read_activity(path, capture_id)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('raw CUPTI changed during qualification')
    if result['participating']:
        result['kernel_count'] = len(result.pop('kernels'))
        result['memset_count'] = len(result.pop('memsets'))
    save(cache,dict(source_identity=identity,capture_id=capture_id,result=result))
    return result


def public_owner(index, api):
    owner = index.owner(api)
    if owner is None or owner[2] != 'shared_dense':
        return owner
    key = owner[:2]
    scopes = index.children[key]
    # The public path has no outer slot/MoE marker. Explicit shared-expert
    # scopes still take precedence; otherwise dispatch..combine encloses aux.
    if any(s['kind'] == 'stage/shared_dense' and s['start'] <= api['start'] <= api['end'] <= s['end'] for s in scopes):
        return owner
    begin = [s['start'] for s in scopes if s['kind'] == 'stage/dispatch']
    end = [s['end'] for s in scopes if s['kind'] == 'stage/combine']
    if begin and end and min(begin) <= api['start'] <= api['end'] <= max(end):
        return (*key, 'aux')
    return owner


def coverage_gate(results):
    total = sum(r['kernel_duration_ns'] for r in results)
    unknown = sum(r['unassigned_duration_ns'] for r in results)
    if total <= 0:
        raise ValueError('empty CUPTI kernel capture')
    coverage = 1-unknown/total
    return dict(passed=coverage >= .99, kernel_time_attributed_fraction=coverage,
        minimum_per_rank_fraction=min(r['attributed_fraction'] for r in results))


def p0_rank(task):
    root, compact_path, output, meta, forwards = task
    tool = stage_tools()
    rank = meta['rank']; path = compact_path/f'rank{rank}.json.gz'
    if sha(path) != meta['cache_SHA256']:
        raise ValueError('compact SHA differs')
    compact = read(path)
    index = tool.ScopeIndex(tool.scopes_from_marks(compact['marks']))
    grid = {(f['forward'], layer) for f in forwards for layer in range(43)}
    if {(s['forward'], s['layer']) for s in index.layers} != grid:
        raise ValueError('all43 layer markers differ from native forward grid')
    received = tool.packets(root/'rows'/f'received-rank{rank}.jsonl.gz')
    if set(received) != grid:
        raise ValueError('received rows do not cover all43 native layers')
    native = {}
    for path in (root/'forwards').glob('*.jsonl'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['dp'] == rank:
                if row['forward'] in native:
                    raise ValueError('duplicate native timer')
                native[row['forward']] = row
    apis = defaultdict(list)
    for api in compact['launch_apis']:
        if api not in apis[api['correlation']]:
            apis[api['correlation']].append(api)
    class PublicIndex:
        def owner(self, api):
            return public_owner(index, api)
    assigned, unknown = defaultdict(lambda: defaultdict(list)), []
    owner_index = PublicIndex()
    for kernel in compact['kernels']:
        owner = tool.exact_owner(kernel, apis, owner_index)
        if owner is None:
            unknown.append(kernel)
        else:
            assigned[owner[:2]][owner[2]].append(kernel)
    rows = []
    forward_info = {f['forward']:f for f in forwards}
    for forward, layer in sorted(grid):
        packet, nr = received[forward,layer], native[forward]
        for field in ('global_tokens','mode','rids'):
            if packet[field] != nr[field]:
                raise ValueError('received/native identity differs: '+field)
        alignment = packet['alignment']; counts = packet['received_expert_rows_aligned']
        if alignment != 128 or len(counts) != 32 or any(type(n) is not int or n < 0 or n % alignment for n in counts):
            raise ValueError('invalid actual public received counts')
        stages = {}
        for stage in tool.STAGES:
            kernels = assigned[forward,layer][stage]
            intervals = tool.union((k['start'],k['end']) for k in kernels)
            stages[stage] = dict(kernels=kernels, interval_union_ns=intervals,
                union_duration_ns=sum(b-a for a,b in intervals),
                kernel_duration_sum_ns=sum(k['end']-k['start'] for k in kernels),
                start_ns=min((k['start'] for k in kernels),default=None),
                end_ns=max((k['end'] for k in kernels),default=None),
                host_scopes=[s for s in index.children[forward,layer] if s['kind']=='stage/'+stage])
        rows.append(dict(rank=rank,forward=forward,layer=layer,global_tokens=nr['global_tokens'],
            local_tokens=nr['global_tokens'][rank],mode=nr['mode'],rids=nr['rids'],
            shape=forward_info[forward]['shape'],forward_phase=forward_info[forward]['phase'],
            received_expert_rows_aligned=counts,alignment=alignment,
            received_expert_rows_physical=None,received_expert_rows_semantic=None,
            source_histograms_available=False,stages=stages,clock='CUPTI ns',
            ownership='exact launch correlation -> explicit host layer/stage scope; public dispatch..combine encloses aux'))
    target = output/f'rank{rank}.jsonl.gz'
    with gzip.open(target,'xt',compresslevel=1) as stream:
        for row in rows:
            stream.write(json.dumps(row,separators=(',',':'))+'\n')
    with gzip.open(output/f'unassigned-rank{rank}.json.gz','xt',compresslevel=1) as stream:
        json.dump(unknown,stream)
    denominator = sum(k['end']-k['start'] for k in compact['kernels'])
    missing = sum(k['end']-k['start'] for k in unknown)
    if not denominator:
        raise ValueError('empty public rank capture')
    return dict(rank=rank,forward_layers=len(rows),forwards=sorted(forward_info),
        kernel_duration_ns=denominator,unassigned_duration_ns=missing,
        attributed_fraction=1-missing/denominator,kernels=len(compact['kernels']),
        unassigned_kernels=len(unknown),output=str(target),SHA256=sha(target))


def qualify_p0(metric, update):
    root = Path(metric['service'])
    if read(root/'arm.json')['name'] != 'P0':
        raise ValueError('public qualification only accepts P0')
    requests = read(Path(metric['cell'])/'requests.json')
    contract = request_contract(requests)
    forwards = native_rows(root,requests)
    if summarize(requests,forwards) != metric['summary']:
        raise ValueError('saved shape/native summary changed')
    audit = metric['cell_audit']
    if not audit['valid'] or audit['external_process_observations']:
        raise ValueError('public capture audit invalid')
    source = verify_historical_sources(root)
    states = read(root/'final-profiler-states.json')
    if len(states) != 8 or any(not s.get('real_row_activity',{}).get('finished') for s in states):
        raise ValueError('all-eight CUPTI window did not finish')
    output = root/'derived-source-free-v1';output.mkdir(exist_ok=True)
    raw_path = root/'raw-activity-qualified.json'
    if not raw_path.exists():
        update('CUPTI_CPU_QUALIFICATION',arm='P0',step='raw-no-source')
        with ProcessPoolExecutor(max_workers=4) as pool:
            raw = list(pool.map(raw_worker,[(p,root.name) for p in sorted((root/'activity').glob('activity-*.jsonl'))]))
        active = [r for r in raw if r['participating']]
        if len(active) != 8 or {r['rank'] for r in active} != set(range(8)):
            raise ValueError('all-eight raw CUPTI process coverage missing')
        save(raw_path,dict(passed_raw_activity=True,CPU_only=True,processes=active,
            unmarked=[r for r in raw if not r['participating']],source_histograms_required=False,
            performance_qualified=False,source_freeze=source))
    compact = output/'compact'
    if not (compact/'manifest.json').exists():
        update('CUPTI_CPU_QUALIFICATION',arm='P0',step='compact')
        with (output/'compact.log').open('w') as log:
            subprocess.run([sys.executable,str(DIAGNOSTIC/'extract.py'),'--capture',str(root),
                '--output',str(compact),'--workers','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
    manifest = read(compact/'manifest.json')
    stages = output/'stages'
    if not (stages/'summary.json').exists():
        stages.mkdir()
        update('CUPTI_CPU_QUALIFICATION',arm='P0',step='stages-no-source')
        with ProcessPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(p0_rank,[(root,compact,stages,m,forwards) for m in manifest['ranks']]))
        if {r['rank'] for r in results} != set(range(8)) or len({tuple(r['forwards']) for r in results}) != 1:
            raise ValueError('all-eight public forward grid differs')
        summary = dict(coverage_gate(results),all8_all43=True,processes=results,CPU_only=True,
            performance_qualified=False,source_histograms_required=False,shape_request_contract=contract,
            source_freeze=source,source_SHA256=sha(__file__),
            denominator='Sum of durations of ALL captured kernels including unassigned; no known-stage filtering',
            phase_union='per forward/layer/rank/stage; overlapping stages must not be added')
        save(stages/'summary.json',summary)
    result = read(stages/'summary.json')
    if not result['passed']:
        raise ValueError('public stage attribution below99%')
    metric = dict(metric,CUPTI_qualification=result,
        source_rows_gate=dict(required=False,status='not_applicable',histogram_verified=False),
        directories=dict(raw=str(root),compact=str(compact),stages=str(stages)))
    save(output/'qualified-metric.json',metric)
    return metric
