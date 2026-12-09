"""G online late windows and H cache strata, CPU preparation/report hooks."""
from collections import Counter,defaultdict
import copy
import hashlib
import json
from pathlib import Path

from benchmarks.prefill_e2e import extra_decode_analysis as analysis
from benchmarks.prefill_e2e import generalization_report_20261024 as reporting
from benchmarks.prefill_e2e import generalization_stats_20261024 as stats
from benchmarks.prefill_e2e import rr_ca_report_20261024 as old_report


def rotate_routes(requests,base,k):
    if type(k)is not int or k<1:raise ValueError('k must be positive integer')
    counters=Counter();result={}
    for row in requests[:384]:
        index=counters[row['chain']];counters[row['chain']]+=1
        result[row['id']]=(base[row['id']]+index//k)%8
    return result


def prepare(which):
    import run_ca_generalization_tail_20261024 as c
    c.CURRENT=which
    config=c.read(c.engine.CONFIG/'campaign.json')
    config.update(name=f'ca-generalization-{which}',blocks=1,window_end=640 if which=='G' else 384,
        arrival_seed=202610241920 if which=='G' else 202610241930,
        arrival_files={'0':str(c.ROOT/f'{which}-arrival-0.json')})
    work=c.engine.old.campaign.load_workload(config)
    c.engine.old.campaign.frozen_arrivals(config,work,0)
    inputs=[c.ROOT/f'{which}-arrival-0.json'];cells=[]
    if which=='G':
        cells=[dict(label=str(rate),rate=rate,policy='cache_aware_rank')for rate in(1,1.5,2)]
        inputs.extend(c.BASE/'prefill-extra-decode-20261021-v3/performance'/f'block-{b}/report.json'for b in range(2))
    elif which=='H':
        donor=c.BASE/'rr-ca-controlled-20261024-v1/routes.json'
        base={r['id']:r['dp_rank']for r in c.read(donor)['routes']}
        predictions=[]
        for k in range(1,33):
            routes=rotate_routes(work.requests,base,k)
            prediction=old_report.radix_simulation(work,routes)
            predictions.append(dict(k=k,hit=prediction['measured256']['hit_rate']))
        choice=min(predictions,key=lambda p:(abs(p['hit']-.5),p['k']))
        selected=rotate_routes(work.requests,base,choice['k'])
        for label,routes in [('natural',base),('hit05',selected)]:
            path=c.ROOT/f'H-{label}-routes.json';c.save(path,routes);inputs.append(path)
            prediction=old_report.radix_simulation(work,routes)
            prediction_path=c.ROOT/f'H-{label}-prediction.json';c.save(prediction_path,prediction);inputs.append(prediction_path)
            cells.append(dict(label=label,rate=.4,policy='cache_aware_rank',routes=str(path),predicted_hit=prediction['measured256']['hit_rate']))
        c.save(c.ROOT/'H-k-selection.json',dict(target=.5,choice=choice,candidates=predictions,
            method='per chain request ordinal; rotate base M0 rank by floor(ordinal/k) mod8',
            assumptions='page256 exact radix, unlimited capacity, sequential completion; actual SWA/cache equality measured'))
        inputs += [donor,c.ROOT/'H-k-selection.json']
    else:raise ValueError(which)
    spec=dict(part=which,kind='online'if which=='G'else'fixed',blocks=1,campaign=config,
        cells=cells,warmup_index=len(cells)-1,hooks_file=str(Path(__file__).resolve()),
        reported_windows=[[128,384],[384,640]]if which=='G'else[[128,384]],
        runtime_modified=False,cache_capacity='default mem.7/SWA.1/KV3125504')
    c.freeze_part(spec,inputs)
    return spec


def after_cell(metric,work,svc,item):
    if work.window!=[128,640]:return
    import run_rr_ca_controlled_20261024 as engine
    rows=analysis.read_rows(Path(metric['cell'])/'requests.jsonl')
    ids=[r['id']for r in rows if 'sent_s'in r]
    views={}
    for window in ([128,384],[384,640]):
        view=copy.copy(work);view.window=window[:]
        derived=dict(metric)
        derived.update(engine.old.native_metrics(svc.run_dir,Path(metric['cell']),view,engine.old.analysis.DEFAULT_RULES,forward_floor=metric['forward_floor']))
        derived['request_summary']=analysis.request_summary(Path(metric['cell']),window)
        measured=[r['id']for r in rows if window[0]<=r['sequence']<window[1]]
        account=analysis.accounting(svc.run_dir,ids,measured,floor=metric['forward_floor'],ceiling=metric['forward_ceiling'],require_metadata=True)
        derived['GPU_accounting']={k:v for k,v in account.items()if k not in('per_request','source_SHA256','forward_detail')}
        derived['measurement_ID_SHA256']=hashlib.sha256(json.dumps(measured,separators=(',',':')).encode()).hexdigest()
        derived['cache_diagnostics_scope']='cache event counters cover the full128:640 cell; per-request hits and native GPU views use this subwindow'
        derived['SWA_observation']=analysis.swa_observation(svc.run_dir,Path(metric['cell']),window,svc.kv.phase)
        views[f'{window[0]}-{window[1]}']=reporting.enrich(derived)
    metric['window_views']=views


def augment_report(report,spec):
    import run_rr_ca_controlled_20261024 as engine
    from benchmarks.prefill_e2e.service import save
    if spec['part']=='G':
        report['window_ratios']={window:{rate:reporting.pair(report['raw']['P0'][rate]['window_views'][window],
            report['raw']['L2-4s'][rate]['window_views'][window])for rate in report['ratios']}for window in('128-384','384-640')}
        maps={}
        for arm,cells in report['raw'].items():
            for rate,m in cells.items():
                rows=[r for r in analysis.read_rows(Path(m['cell'])/'requests.jsonl')if r['sequence']<640]
                valid=[r for r in rows if r['status']=='COMPLETED'and type(r.get('dp_rank'))is int]
                path=Path(m['cell']).parent/'actual-routes-640.json'
                result=dict(arm=arm,rate=rate,count=len(valid),complete=len(valid)==640,
                    source_requests=str(Path(m['cell'])/'requests.jsonl'),
                    routes=[{k:r.get(k)for k in('sequence','id','dp_rank','cached_tokens')}for r in valid])
                save(path,result);maps[f'{arm}@{rate}']=dict(path=str(path),count=len(valid),complete=result['complete'])
        report['actual_640_maps']=maps
        report['interpretation']='Online gateway routing and cache contents may differ across arms; late window is a reference, not a controlled-cache causal comparison.'
    if spec['part']=='H':
        report['predicted_hit']={x['label']:x['predicted_hit']for x in spec['cells']}
        donor=engine.REPO/'validation/agentx/2026-10-24/rr-ca-controlled-v1'
        rr=[]
        for block in range(2):
            data=json.loads((donor/f'A-block-{block}/report.json').read_text())
            m=data['raw'];rr.append(dict(block=block,ratio=data['ratios']['0.4']['latency']['GM'],
                hit={arm:m[arm]['0.4']['request_summary']['hit_rate']for arm in('P0','L2-4s')}))
        report['RR04_reference']=rr
        report['interpretation']='H uses one paired restart only; no block CI. RR reference uses different online rank cycling. Hit-rate effect is confounded with actual new token/s; both are reported.'


def finalize_part(output,reports,spec):
    if spec['part']=='G':
        output['window_statistics']={window:{rate:{measure:stats.block_interval([r['window_ratios'][window][rate]['three_GM_ratios'][measure]for r in reports])
            for measure in('sent_to_finish','planned_to_finish','both_unheld_sent_to_finish')}for rate in reports[0]['ratios']}for window in('128-384','384-640')}
        output['actual_640_maps']=reports[0]['actual_640_maps']
        output['online_cache_difference_labels']={window:{rate:r['labels']for rate,r in reports[0]['window_ratios'][window].items()}for window in('128-384','384-640')}
        base=Path(__file__).resolve().parents[3]/'prefill-extra-decode-20261021-v3/performance'
        old=[json.loads((base/f'block-{b}/report.json').read_text())for b in range(2)]
        merged={}
        for rate in ('1','2'):
            pairs=[]
            for r in old:
                arms=[]
                for arm in ('P0','L2-4s'):
                    m=dict(r['raw'][arm][rate]);m['held50ms']=stats.delay_counts(m)
                    m['interpretation_labels']=m.get('interpretation_labels',[])
                    arms.append(m)
                pairs.append(reporting.pair(*arms))
            pairs += [r['window_ratios']['128-384'][rate]for r in reports]
            merged[rate]={measure:stats.block_interval([p['three_GM_ratios'][measure]for p in pairs])for measure in('sent_to_finish','planned_to_finish','both_unheld_sent_to_finish')}
        output['v3_plus_G_early_window']=dict(statistics=merged,warning='Online references; cache contents differ across arms. All three restart blocks retained, not a fixed-cache causal effect.')
    else:
        output['hit_curve']={label:dict(theoretical=reports[0]['predicted_hit'][label],
            actual={arm:reports[0]['raw'][arm][label]['request_summary']['hit_rate']for arm in('P0','L2-4s')},
            uncached_tokens_per_s={arm:reports[0]['raw'][arm][label]['uncached_tokens_per_s']for arm in('P0','L2-4s')},
            ratio=reports[0]['ratios'][label]['three_GM_ratios'])for label in reports[0]['ratios']}
        output['RR04_reference']=reports[0]['RR04_reference']
