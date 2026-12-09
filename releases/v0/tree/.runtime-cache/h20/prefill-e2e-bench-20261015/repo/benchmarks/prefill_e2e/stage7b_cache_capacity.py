"""Host-only cache-capacity controls; inference snapshots stay unchanged."""
import copy
import importlib.util
import json
from pathlib import Path
import random
import threading
import time

from benchmarks.prefill_e2e import service
from benchmarks.prefill_e2e.stage7b_service import StageService


ARMS=('P0','FG','L2-4s')
MIN_FREE_MIB=4096
DEVIATION='偏离公版默认：按 agent 前缀复用场景调大缓存容量，用户 10-20 决定'


def configure_common(original, fraction):
    if fraction not in (.8,.75):raise ValueError('only user-authorized memory fractions')
    result=copy.deepcopy(original)
    args=result['server_args']
    args[args.index('--mem-fraction-static')+1]=str(fraction)
    if '--swa-full-tokens-ratio' in args:raise ValueError('duplicate SWA control')
    args+=['--swa-full-tokens-ratio','0.3']
    expected=result['expected_server_info']
    # The original --max-total-tokens remains an upper bound, not a pin:
    # KVCacheConfigurator takes min(profiled, user_limit). Record actual pools.
    expected.pop('max_total_num_tokens',None)
    expected.update(mem_fraction_static=fraction,swa_full_tokens_ratio=.3)
    result['cache_capacity_deviation']=DEVIATION
    return result


def validate_capacity(info):
    records=info.get('internal_states',[])
    if len(records)!=8:raise ValueError('actual capacity needs all8 schedulers')
    capacity=info.get('max_total_num_tokens')
    if type(capacity) is not int or not 0<capacity<=3125504 or capacity%256:
        raise ValueError('invalid profiled/page-aligned actual KV capacity')
    requested=info.get('max_total_tokens')
    if requested!=3125504 or capacity>requested:
        raise ValueError('requested KV upper bound changed')
    for row in records:
        # Scheduler ServerArgs retains the requested upper bound; the
        # memory_usage field reports its actual, profiled allocation.
        if (row.get('max_total_tokens')!=requested or
            row.get('memory_usage',{}).get('token_capacity')!=capacity):
            raise ValueError('actual worker/server KV capacities disagree')


# Load the existing host service under a private module name. Replace only
# its old fixed-capacity validator, retaining its exact startup, cold receipts,
# source/native/connection checks, clocks, schemeA probes and cleanup methods.
_spec=importlib.util.spec_from_file_location('_stage7b_capacity_host_service',
    Path(__file__).with_name('stage7b_service.py'))
_private=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_private)
_private.verify_capacities=validate_capacity


class CapacityService(_private.StageService):
    def start(self):
        info=super().start()
        service.save(self.run_dir/'actual-capacity.json',dict(
            max_total_num_tokens=info['max_total_num_tokens'],
            mem_fraction_static=info['mem_fraction_static'],
            swa_full_tokens_ratio=info['swa_full_tokens_ratio'],
            note=DEVIATION,old_fixed_KV_requirement_superseded_by_user=True))
        return info


def sampled_peak(path, begin=None, end=None):
    peak={}; samples=0; errors=0
    with Path(path).open() as stream:
        for line in stream:
            if not line.endswith('\n'):continue
            row=json.loads(line)
            if begin is not None and row['time']<begin:continue
            if end is not None and row['time']>end:continue
            if row.get('error'):errors+=1;continue
            if row.get('external_gpu_pids'):raise ValueError('foreign GPU in baseline memory source')
            samples+=1
            for card in row['cards']:
                d=str(card['index']);peak[d]=max(peak.get(d,0),card['memory_mib'])
    if set(peak)!=set(map(str,range(8))):raise ValueError('baseline memory audit lacks all8')
    return dict(per_GPU_peak_mib=peak,samples=samples,errors=errors,source=str(path),
                begin_wall_s=begin,end_wall_s=end,sampled_not_instantaneous_peak=True)


def memory_gate(peak,total):
    margin={d:total[d]-value for d,value in peak.items()}
    return dict(passed=set(margin)==set(map(str,range(8))) and min(margin.values())>=MIN_FREE_MIB,
        per_GPU_peak_mib=peak,per_GPU_free_at_peak_mib=margin,min_free_mib=min(margin.values()),
        minimum_required_mib=MIN_FREE_MIB)


def memory_or_oom(text):
    lower=text.lower()
    return any(marker in lower for marker in ('cuda out of memory','cuda error: out of memory',
        'outofmemoryerror','cuda_error_out_of_memory','cudamalloc failed','cublas_status_alloc_failed'))


class CapacityInsufficient(RuntimeError):pass


def stress(svc, seed):
    """Untimed, all8 concurrent prefill; prove full4096-token chunks per DP."""
    from benchmarks.prefill_e2e.stage7b_metrics import last_forward
    svc.flush()
    floor=last_forward(svc.run_dir)
    rng=random.Random(seed)
    # Eight requests per DP, 65536 fresh tokens each: ~2min at32K tok/s.
    ids=[[rng.randrange(1000,120000) for _ in range(65536)] for _ in range(64)]
    results={};errors=[]
    def one(i):
        try:
            svc.check_audit()
            value=service.post(svc.url+'/generate',json.dumps(dict(input_ids=ids[i],routed_dp_rank=i%8,
                rid=f'cache-capacity-stress/{seed}/{i}',sampling_params=dict(max_new_tokens=1,temperature=0))).encode(),1800)
            meta=value['meta_info']
            if meta['prompt_tokens']!=65536 or meta['completion_tokens']!=1:
                raise ValueError('stress request token accounting mismatch')
            results[i]=dict(rank=i%8,prompt_tokens=meta['prompt_tokens'],cached_tokens=meta['cached_tokens'])
        except BaseException as error:errors.append(repr(error))
    threads=[threading.Thread(target=one,args=(i,)) for i in range(64)]
    for thread in threads:thread.start()
    for thread in threads:thread.join()
    if errors or len(results)!=64:raise RuntimeError('all8 stress failed: '+repr(errors))
    svc.drain()
    full={str(d):0 for d in range(8)}
    for path in (svc.run_dir/'forwards').glob('*.jsonl'):
        with path.open() as stream:
            for line in stream:
                if not line.endswith('\n'):continue
                row=json.loads(line);d=row['dp']
                if row['forward']>floor and row['mode'] in ('EXTEND','MIXED') and row['global_tokens'][d]==4096:
                    full[str(d)]+=1
    receipt=dict(seed=seed,requests=results,full_chunk_forwards_per_DP=full,
        full_chunk_all8=all(full.values()),profiled=False,counts_as_timing=False)
    service.save(svc.run_dir/'capacity-stress.json',receipt)
    if not receipt['full_chunk_all8']:raise RuntimeError('stress did not fill chunks on all8')
    return receipt
