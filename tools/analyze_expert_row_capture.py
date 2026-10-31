#!/usr/bin/env python3
"""Derive M1 source persistence and expert imbalance from async row logs."""
import argparse,base64,gzip,hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from profiler.async_chain import estimate_attention
from profiler.migration import stats
from profiler.migration_capacity import persistence


def decode_expert_rows(row):
    if 'expert_rows' in row:return np.asarray(row['expert_rows'],dtype=np.int64)
    if row['expert_rows_encoding']!={'dtype':'<i4','shape':[43,256]}:raise ValueError('Unknown histogram encoding')
    values=np.frombuffer(base64.b64decode(row['expert_rows_b64'],validate=True),dtype='<i4')
    if values.size!=43*256:raise ValueError('Truncated histogram')
    return values.reshape(43,256).astype(np.int64)


def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--off',type=Path,required=True)
    p.add_argument('--cost-table',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    clock_files=sorted((a.capture/'rows').glob('clock-dp*.json'));clock_reports=[json.load(open(p)) for p in clock_files]
    clocks={r['dp']:r for r in clock_reports};clock_factors={}
    if clock_reports:
        if set(clocks)!=set(range(8)):raise ValueError('Incomplete end clock calibration')
        clock_factors={g:clocks[0]['elapsed_ms_start_to_end']/clocks[g]['elapsed_ms_start_to_end'] for g in clocks}
    end_bound=clocks.get(0,{}).get('end_alignment_bound_ms',0)
    model=json.load(open(a.cost_table));bounds=json.load(open(a.capture/'case-boundaries.json'))
    config_path=a.capture/'model-config.json'
    if config_path.exists():
        config=json.load(open(config_path));ratios=config['compress_ratios'][:43]
        if config['num_hidden_layers']!=43 or len(ratios)!=43:raise ValueError('Capture requires43 main layers; MTP excluded')
        model_config_provenance={'sha256':hashlib.file_digest(config_path.open('rb'),'sha256').hexdigest(),'source':'Frozen mounted model config; first43 main layers, MTP excluded'}
    else:
        ratios=[0,0]+[4,128]*20+[4]
        model_config_provenance={'source':'Historical DeepSeekV4 43-layer default; no config snapshot supplied, diagnostic only'}
    rows=defaultdict(dict);sources=[]
    for path in sorted((a.capture/'rows').glob('*.jsonl.gz')):
        sources.append({'path':str(path),'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest()})
        for line in gzip.open(path,'rt'):
            r=json.loads(line);case=next((b['case'] for b in bounds if b['start_host_monotonic_ns']<=r['host_monotonic_ns']<=b['end_host_monotonic_ns']),None)
            if case is None or case.startswith('warmup'):continue
            key=case,r['forward']
            if r['dp'] in rows[key]:raise ValueError('Duplicate forward rank')
            rows[key][r['dp']]=r
    actual=[];predicted=[];metrics=[];unqualified=[];mismatches=[];epoch_bound=max((r.get('epoch_alignment_bound_ms',0) for rs in rows.values() for r in rs.values()),default=None)
    counts_by_case=defaultdict(list);forward_predictions=[]
    for (case,f),rs in sorted(rows.items()):
        if set(rs)!=set(range(8)):raise ValueError('Incomplete EP8 row capture '+str((case,f,list(rs))))
        histogram=np.stack([decode_expert_rows(rs[g]) for g in range(8)])
        # Source-local row counts before dispatch: no padding or alignment inflation is imputed.
        for g,r in rs.items():
            q=sum(r.get('extend_lens') or []) if r['mode'] in ['EXTEND','MIXED'] else 0
            if q and len(r['layers'])!=43:raise ValueError('Active source missing router layers')
            if q:
                for layer in r['layers']:
                    observed=int(histogram[g,layer].sum())
                    if observed!=q*6:mismatches.append({'case':case,'forward':f,'dp':g,'layer':layer,'expected':q*6,'observed':observed})
        active=[g for g,r in rs.items() if r['mode'] in ['EXTEND','MIXED'] and sum(r.get('extend_lens') or [])>0]
        total=histogram[active].sum(axis=0)
        if len(active)>=2:counts_by_case[case].append((f,total))
        s_votes=[];p_votes=[];payload=[]
        times={g:{l:(start,end*clock_factors.get(g,1)) for l,start,end in r['attention_ms_from_common_epoch']} for g,r in rs.items()}
        for layer in range(43):
            typ='C'+str(ratios[layer]);active=[g for g,r in rs.items() if r['mode'] in ['EXTEND','MIXED'] and sum(r.get('extend_lens') or [])>0]
            costs=[]
            for g in active:
                r=rs[g];feature={'layer_type':typ,'query_lens':r['extend_lens'],'prefix_lens':r['prefix_lens'],'query_tokens':sum(r['extend_lens'])}
                cost=estimate_attention(feature,model);costs.append((cost['cost_ms'],g,cost))
                if not cost['calibrated_query_bucket'] or not cost['calibrated_prefix_range']:unqualified.append({'case':case,'forward':f,'layer':layer,'dp':g,'headline':len(active)>=2 and typ!='C0'})
            if len(active)>=2 and typ!='C0':
                if any(layer not in times[g] for g in active):raise ValueError('Missing attention timing')
                order=sorted(active,key=lambda g:(times[g][layer][1],g));source=order[-1]
                gap=times[source][layer][1]-times[order[-2]][layer][1]
                actual.append({'case':case,'forward':f,'layer':layer,'layer_type':typ,'active_dp':len(active),'latest_attention_dp':source,'arrival_gap_ms':gap,'order_resolved':gap>epoch_bound+end_bound+max(float(np.spacing(np.float32(times[g][layer][1]))) for g in active),
                    'possible_latest_sources':[g for g in active if times[source][layer][1]-times[g][layer][1]<=epoch_bound+end_bound+max(float(np.spacing(np.float32(times[h][layer][1]))) for h in active)]})
                costs.sort();ps=costs[-1][1];pgap=costs[-1][0]-costs[-2][0]
                predicted.append({'case':case,'forward':f,'layer':layer,'layer_type':typ,'active_dp':len(active),'latest_attention_dp':ps,'predicted_gap_ms':pgap,'actual_source':source,'prediction_hit':ps==source})
                if typ=='C4':s_votes.append(source);p_votes.append(ps)
                early=[g for g in active if g!=source]
                payload.append({'layer':layer,'layer_type':typ,'source':source,'early_rows_on_source_owner':int(histogram[early,layer,source*32:(source+1)*32].sum())})
            for owner in range(8):
                v=total[layer,owner*32:(owner+1)*32];mean=float(v.mean())
                if len(active)<2:continue
                metrics.append({'case':case,'forward':f,'layer':layer,'layer_type':typ,'owner':owner,'cv':float(v.std()/mean) if mean else None,'max_over_mean':float(v.max()/mean) if mean else None,'rows':int(v.sum())})
        def mode(v):return min(Counter(v),key=lambda s:(-Counter(v)[s],s)) if v else None
        modal=mode(s_votes);modal_payload=0
        c4=[r for r in actual if r['case']==case and r['forward']==f and r['layer_type']=='C4']
        certain=Counter(r['possible_latest_sources'][0] for r in c4 if len(r['possible_latest_sources'])==1)
        possible=Counter(g for r in c4 for g in r['possible_latest_sources'])
        certified=modal is not None and certain[modal]>max((possible[g] for g in possible if g!=modal),default=0)
        if modal is not None:
            for layer in range(43):
                if ratios[layer]==0:continue
                earlier=[g for g in active if g!=modal and times[g][layer][1]<times[modal][layer][1]]
                modal_payload+=int(histogram[earlier,layer,modal*32:(modal+1)*32].sum())
        forward_predictions.append({'case':case,'forward':f,'actual_source':mode(s_votes),'predicted_source':mode(p_votes),'payload_by_layer':payload,
                                    'actual_source_certified_within_clock_bounds':certified,
                                    'early_rows_on_forward_modal_source_owner':modal_payload,
                                    'early_rows_on_actual_source_owner_per_forward':sum(v['early_rows_on_source_owner'] for v in payload)})
    correlation=[]
    for case,fs in sorted(counts_by_case.items()):
        pairs=[(x,y) for x,y in zip(fs,fs[1:]) if y[0]==x[0]+1]
        if len(pairs)<2:continue
        before=np.stack([x[1] for x,y in pairs]);after=np.stack([y[1] for x,y in pairs])
        for l in range(43):
            if ratios[l]==0:continue
            for e in range(256):
                x,y=before[:,l,e],after[:,l,e]
                value=float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else None
                correlation.append({'case':case,'layer':l,'expert':e,'adjacent_pairs':len(pairs),'correlation':value})
    on=json.load(open(a.capture/'wide-staggered/summary.json'))['latency_geomean_s'];off=json.load(open(a.off/'wide-staggered/summary.json'))['latency_geomean_s'];overhead=100*(on/off-1)
    result={'schema':'async-moe-forward-expert-rows-v1','source_files':sources,'model_config':model_config_provenance,'forwards':len(rows),'expert_row_total_mismatches':mismatches,
            'latency_overhead':{'on_geomean_s':on,'off_geomean_s':off,'change_percent':overhead,'below_1_percent':overhead<1,
                               'qualification':'Single cohort pair with identical prompts and RR phase; diagnostic overhead screen, not a precise speedup estimate.'},
            'attention_clock':{'source':'MQALayer.forward completion CUDA events; one startup IPC GPU0 epoch, no per-forward barriers. Ring D2H event query precedes elapsed-time reads.',
                               'epoch_alignment_bound_ms':epoch_bound,'end_alignment_bound_ms':end_bound,'end_clock_reports':clock_reports,'clock_factors':clock_factors,'drift_correction_complete':bool(clock_reports),'qualification':'Independent startup/end calibration streams, GPU0 IPC release/join, affine rescale device clocks to GPU0 elapsed duration. Startup/end bounds and float32 timestamp spacing mark unresolved near ties. Constant clock-rate drift assumed; this is module completion, not last classified attention kernel.'},
            'actual_persistence':persistence(actual),'actual_source_order_resolved_fraction':sum(r['order_resolved'] for r in actual)/len(actual) if actual else None,'predicted_persistence':persistence(predicted),
            'actual_forward_modal_certified_fraction':sum(r['actual_source_certified_within_clock_bounds'] for r in forward_predictions)/sum(r['actual_source'] is not None for r in forward_predictions) if any(r['actual_source'] is not None for r in forward_predictions) else None,
            'certified_modal_persistence':persistence([{'case':r['case'],'forward':r['forward'],'layer_type':'C4','active_dp':2,'latest_attention_dp':r['actual_source']} for r in forward_predictions if r['actual_source_certified_within_clock_bounds']]),
            'predicted_source_distribution':dict(Counter(r['predicted_source'] for r in forward_predictions if r['predicted_source'] is not None)),
            'predicted_gap_ms':{t:stats(r['predicted_gap_ms'] for r in predicted if r['layer_type']==t) for t in ['C4','C128']},
            'prediction_hits':{t:{'n':sum(r['layer_type']==t for r in predicted),'hit_fraction':np.mean([r['prediction_hit'] for r in predicted if r['layer_type']==t]).item()} for t in ['C4','C128']},
            'uncalibrated_cost_features':len(unqualified),'uncalibrated_headline_cost_features':sum(r['headline'] for r in unqualified),'headline_cost_feature_count':sum(r['active_dp'] for r in actual),'expert_imbalance':{f:stats(r[f] for r in metrics if r[f] is not None and r['layer_type']!='C0') for f in ['cv','max_over_mean']},
            'expert_adjacent_forward_correlation':stats(r['correlation'] for r in correlation if r['correlation'] is not None),
            'scope':'Derived headline statistics: C4/C128 with at least two prefill sources; raw row capture has all43 layers, includes HashTopK first3 layers. Valid local input rows only, excluding DP padding.',
            'payload_rows_per_forward':stats(r['early_rows_on_actual_source_owner_per_forward'] for r in forward_predictions if r['actual_source'] is not None),
            'modal_source_payload_rows_per_forward':stats(r['early_rows_on_forward_modal_source_owner'] for r in forward_predictions if r['actual_source'] is not None),
            'forwards_detail':forward_predictions,'expert_imbalance_detail':metrics,'expert_correlation_detail':correlation,'actual_layers':actual,'predicted_layers':predicted}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with gzip.GzipFile(filename=str(a.output),mode='wb',mtime=0) as f:f.write(json.dumps(result,separators=(',',':')).encode())
    summary={k:v for k,v in result.items() if k not in ['forwards_detail','expert_imbalance_detail','expert_correlation_detail','actual_layers','predicted_layers']}
    a.output.with_name(a.output.name.removesuffix('.json.gz')+'-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('expert capture',len(rows),'mismatches',len(mismatches),'overhead',overhead,'epoch bound',epoch_bound,flush=True)

if __name__=='__main__':main()
