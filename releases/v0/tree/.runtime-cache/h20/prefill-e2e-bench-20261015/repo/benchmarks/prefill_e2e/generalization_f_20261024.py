"""F enlarged cache only; original runtime/cold/source/numerical checks retained."""
import copy
import importlib.util
import json
from pathlib import Path
import re
import statistics
import time

from benchmarks.prefill_e2e import extra_decode_analysis as analysis
from benchmarks.prefill_e2e import generalization_f_model_20261024 as model
from benchmarks.prefill_e2e import generalization_stats_20261024 as stats
from benchmarks.prefill_e2e import stage7b_cache_capacity as capacities
from benchmarks.prefill_e2e import extra_decode_receipts as receipts
from benchmarks.prefill_e2e.service import save,container_path


def configure_common(default):
    # Exactly the two user-approved F settings; requested fullKV upper bound,
    # chunk/admission/image/runtime/connection flags remain unchanged.
    result=capacities.configure_common(default,.8)
    result['cache_capacity_deviation']='User10-24 F only: both arms mem.8/SWA.3; actual profiled all8 capacities reported, not mixed with default-cache results.'
    return result


def verify_protocol_modules(service,info,engine):
    if info['mem_fraction_static']!=.8 or info['swa_full_tokens_ratio']!=.3 or info['disable_overlap_schedule']:
        raise ValueError('F cache/overlap controls changed')
    if info['chunked_prefill_size']!=4096:raise ValueError('F DP chunk not4096')
    workers={engine.cache.read(p)['pid']for p in(service.run_dir/'backend').glob('startup-*.json')}
    loaded=[engine.cache.read(p)for p in(service.run_dir/'backend').glob('protocol-loaded-*.json')if engine.cache.read(p)['pid']in workers]
    expected=engine.cache.read(engine.CONFIG/'source-receipt.json')[service.arm['name']]
    if len(loaded)!=8:raise ValueError('F actual all8 scheduler receipts missing')
    for entry in loaded:
        for path,digest in entry['modules'].items():
            target=container_path(Path(expected['destination'])/'srt/managers'/Path(path).name,service.arm['mounts'])
            if digest!=expected['runtime_modules'][Path(path).name] or path!=target:raise ValueError('F actual scheduler module mismatch')
    save(service.run_dir/'protocol-load-verification.json',dict(passed=True,all8=loaded,resolved_chunk=4096))


def with_service(arm,directory,action):
    import run_rr_ca_controlled_20261024 as engine
    # Isolated HOST service copy: replace only fixed-capacity validation and
    # keep the isolated output-budget snapshot's exact cold-file validator.
    definition=importlib.util.spec_from_file_location('_F_host_service',Path(receipts.private.__file__))
    host=importlib.util.module_from_spec(definition);definition.loader.exec_module(host)
    host.validate_cold=receipts.validate_cold
    host.verify_capacities=capacities.validate_capacity
    class FService(host.StageService):
        prepare_cache=engine.ControlledService.prepare_cache
        def start(self):
            info=super().start();verify_protocol_modules(self,info,engine)
            sizes={}
            for line in(self.run_dir/'server.log').read_text().splitlines():
                found=re.search(r'\bDP(\d+)\b.*Initialize DeepSeekV4TokenToKVPool.*swa_size=(\d+)',line)
                if found:sizes[found[1]]=int(found[2])
            # Match log variants with the rank before the initialization text.
            if set(sizes)!=set(map(str,range(8))):raise ValueError('F all8 actual SWA pools missing')
            save(self.run_dir/'actual-capacity.json',dict(max_total_num_tokens=info['max_total_num_tokens'],
                requested_upper_bound=info['max_total_tokens'],SWA_tokens_per_DP=sizes,
                mem_fraction_static=.8,swa_full_tokens_ratio=.3,all8_profiled_capacity_valid=True))
            return info
    default_config=engine.CONFIG
    # Reuse the full lifecycle function; substitute host service + common
    # configuration only for this call, then restore them before any report.
    original_class=engine.protocol.ProtocolService
    original_read=engine.protocol.read
    def read(path):
        value=original_read(path)
        return configure_common(value)if Path(path)==default_config/'common.json'else value
    engine.protocol.ProtocolService=FService;engine.protocol.read=read
    try:return engine.protocol.with_service(arm,directory,action)
    finally:engine.protocol.ProtocolService=original_class;engine.protocol.read=original_read


def prepare():
    import run_ca_generalization_tail_20261024 as c
    from benchmarks.prefill_e2e.ca_concurrency import measurement_window
    c.CURRENT='F'
    config=c.read(c.engine.CONFIG/'campaign.json')
    config.update(name='ca-generalization-F',blocks=3,
        workload=str(c.BASE/'workloads/agentx-r64-active64-g33-20261021-v1'),
        arrival_seed=202610241940,arrival_files={str(b):str(c.ROOT/f'F-arrival-{b}.json')for b in range(3)})
    config.pop('window_end',None)
    work=c.engine.old.campaign.load_workload(config)
    window=measurement_window(work.requests,roots=64,turns=2,count=256)
    work.window=window[:];config['window_end']=window[1]
    processes=[c.engine.old.campaign.frozen_arrivals(config,work,b)for b in range(3)]
    existing=[c.read(c.DONOR/'performance/D'/f'block-{b}/report.json')for b in range(4)]
    service_seconds=statistics.median(r['raw']['P0']['1']['request_summary']['finished_minus_sent']['p90']for r in existing)
    rates=model.select_rates(work.requests,processes[0]['cumulative_unit'],window,service_seconds)
    if not rates['selected']:raise ValueError('F has no model-qualified rates')
    routes,loads=model.root_lpt(work.requests[:window[1]])
    forecast=model.swa_forecast(work,routes,swa_tokens=684000,full_tokens=2280000)
    forecast['lower_capacity_sensitivity']=model.swa_forecast(work,routes,swa_tokens=600000,full_tokens=2000000)
    forecast['no_eviction_reference']=model.swa_forecast(work,routes,swa_tokens=1000000000,full_tokens=1000000000)
    save(c.ROOT/'F-predictions.json',dict(cache=forecast,held=rates,window_receipt=work.window_receipt(),
        same_rank_affinity=c.read(work.path/'sequence.json')['round_robin_same_rank_fraction'],
        route_forecast_loads=loads,service_time_calibration='Median of four D P0@1RPS measured p90 request latencies; conservative constant-time dependency model, not a throughput prediction.'))
    common=configure_common(c.read(c.engine.CONFIG/'common.json'));save(c.ROOT/'F-common.json',common)
    cells=[dict(label=f'{r:g}',rate=r,policy='cache_aware_rank')for r in rates['selected']]
    spec=dict(part='F',kind='online',blocks=3,campaign=config,cells=cells,window=window,warmup_index=len(cells)-1,
        hooks_file=str(Path(__file__).resolve()),layout='block0 online AB, block1 frozen BA, block2 frozen AB',
        default_cache_comparison=False,cache_capacity='mem.8/SWA.3; actual profile per arm/all8, upperbound3125504 unchanged',
        runtime_modified=False)
    inputs=[c.ROOT/'F-predictions.json',c.ROOT/'F-common.json',Path(model.__file__),Path(capacities.__file__),
        *(c.ROOT/f'F-arrival-{b}.json'for b in range(3))]
    inputs +=[c.DONOR/'performance/D'/f'block-{b}/report.json'for b in range(4)]
    inputs +=[work.path/name for name in work.manifest['files']if name!='tokens.bin']
    c.freeze_part(spec,inputs)
    return spec


def block_setup(spec,block,work,cells):
    if block==0:return
    import run_rr_ca_controlled_20261024 as engine
    path=engine.ROOT/'F-M64.json';receipt=engine.ROOT/'F-M64-receipt.json'
    if not path.exists():raise ValueError('F online table M64 not generated')
    binding=engine.cache.read(receipt)
    if engine.cache.sha(path)!=binding['routes_SHA256']or engine.cache.sha(binding['source'])!=binding['source_SHA256']:
        raise ValueError('generated M64 changed')
    for item in cells:item['routes']=str(path)


def augment_report(report,spec):
    import run_rr_ca_controlled_20261024 as engine
    report['routing_mode']='online'if report['block']==0 else'frozen_M64'
    report['cache_capacities']={}
    for arm,cells in report['raw'].items():
        capacities_seen={}
        for label,m in cells.items():
            service=Path(m['service']);path=service/'actual-capacity.json'
            capacities_seen[str(service)]=engine.cache.read(path)
        report['cache_capacities'][arm]=capacities_seen
    if report['block']==0:
        middle=spec['cells'][len(spec['cells'])//2]['label']
        source=Path(report['raw']['P0'][middle]['cell'])/'requests.jsonl'
        rows=[r for r in analysis.read_rows(source)if r['sequence']<spec['window'][1]]
        if len(rows)!=spec['window'][1]or any(r['status']!='COMPLETED'or type(r.get('dp_rank'))is not int for r in rows):
            raise ValueError('F middle-rate online P0 cannot supply complete M64')
        path=engine.ROOT/'F-M64.json';save(path,{r['id']:r['dp_rank']for r in rows})
        save(engine.ROOT/'F-M64-receipt.json',dict(source=str(source),source_SHA256=engine.cache.sha(source),
            routes_SHA256=engine.cache.sha(path),count=len(rows),middle_rate=middle,generated_before_frozen_blocks=True))
        report['M64_receipt']=engine.cache.read(engine.ROOT/'F-M64-receipt.json')
    report['interpretation']='F only enlarged-cache configuration; online result kept separate from two frozen-map restart blocks; no tuning to pass99% cache equality.'


def finalize_part(output,reports,spec):
    import run_rr_ca_controlled_20261024 as engine
    output['online_reference']=reports[0]['ratios']
    output['statistics']={label:{measure:stats.block_interval([r['ratios'][label]['three_GM_ratios'][measure]for r in reports[1:]])
        for measure in('sent_to_finish','planned_to_finish','both_unheld_sent_to_finish')}for label in reports[0]['ratios']}
    output['frozen_restart_blocks']=2
    output['predictions']=engine.cache.read(engine.ROOT/'F-predictions.json')
    output['cache_capacities']=[r['cache_capacities']for r in reports]
