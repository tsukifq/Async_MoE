"""Auditable M1 input adapter for the CPU migration model."""
from collections import Counter, defaultdict
import base64
import gzip
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

from profiler.async_chain import estimate_attention, union_ns
from profiler.migration_sim import Frame, GemmCurve, Parameters


def read_json(path):
    path = Path(path)
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        return json.load(f)


def raw_capture(directory):
    directory = Path(directory)
    bounds = read_json(directory / "case-boundaries.json")
    clocks = {r["dp"]: r for r in (read_json(p) for p in (directory/"rows").glob("clock-dp*.json"))}
    if set(clocks) != set(range(8)):
        raise ValueError("Eight end-clock calibration records required")
    ratios = read_json(directory/"model-config.json")["compress_ratios"][:43]
    rows = defaultdict(dict)
    for path in sorted((directory/"rows").glob("rows-*.jsonl.gz")):
        for line in gzip.open(path, "rt"):
            r = json.loads(line)
            case = next((b["case"] for b in bounds if b["start_host_monotonic_ns"] <= r["host_monotonic_ns"] <= b["end_host_monotonic_ns"]), None)
            if case is None or case.startswith("warmup"):
                continue
            key = case, r["forward"]
            if r["dp"] in rows[key]:
                raise ValueError("Duplicate source record")
            rows[key][r["dp"]] = r
    out = []
    for (case, forward), rs in sorted(rows.items()):
        if set(rs) != set(range(8)):
            raise ValueError("Incomplete forward")
        hist, times, q, prefix = [], np.full((43, 8), np.nan), [], []
        for s in range(8):
            r = rs[s]
            if r["expert_rows_encoding"] != {"dtype": "<i4", "shape": [43, 256]}:
                raise ValueError("Unknown expert row encoding")
            values = np.frombuffer(base64.b64decode(r["expert_rows_b64"], validate=True), dtype="<i4").reshape(43, 256)
            if np.any(values < 0):raise ValueError("Negative row count")
            hist.append(values)
            qs = sum(r.get("extend_lens") or []) if r["mode"] in ("EXTEND", "MIXED") else 0 if r["mode"] == "IDLE" else len(r["rids"])
            q.append(qs)
            prefix.append(sum(a*b for a,b in zip(r.get("extend_lens") or [], r.get("prefix_lens") or []))/qs if qs else 0)
            if qs and not np.all(values.sum(axis=1) == qs*6):
                raise ValueError("Row totals do not match local input tokens")
            factor = clocks[0]["elapsed_ms_start_to_end"] / clocks[s]["elapsed_ms_start_to_end"]
            for l, start, end in r["attention_ms_from_common_epoch"]:
                times[l, s] = end*factor
        out.append(dict(case=case, forward=forward, ranks=rs, rows=np.stack(hist, axis=1).astype(float),
                        q=np.asarray(q), prefix=np.asarray(prefix), ends=times, types=[f"C{x}" for x in ratios]))
    return out


def feature(r, typ):
    if 'query_tokens' in r:
        query=r['query_tokens'];qs=r.get('query_lens') or [];ps=r.get('prefix_lens') or []
    elif r['mode'] in ('EXTEND','MIXED'):
        qs=r.get('extend_lens') or [];ps=r.get('prefix_lens') or [];query=sum(qs)
    elif r['mode']=='IDLE':query=0;qs=[];ps=[]
    else:
        # Decode records can retain stale extend_lens from the preceding prefill.
        query=len(r['rids']);qs=[1]*query;ps=r.get('input_lens') or [0]*query
    return {"layer_type":typ,"query_tokens":query,"query_lens":qs,"prefix_lens":ps}


def predicted_cost(ranks, model):
    return np.asarray([(estimate_attention(feature(ranks[s], "C4"), model) or {"cost_ms": 0})["cost_ms"] for s in range(8)])


def align_histograms(rs, candidates):
    q = np.array([rs[0,s]["query_tokens"] for s in range(8)])
    prefix = np.array([max(rs[0,s].get("prefix_lens") or [0]) for s in range(8)])
    if not candidates:raise ValueError("Missing same-case row capture")
    chosen = min(candidates, key=lambda c: (np.abs(c["q"]-q).sum(), np.abs(c["prefix"]-prefix).sum(), c["forward"]))
    hist = chosen["rows"].copy()
    donors = []
    for s in range(8):
        if chosen["q"][s]:hist[:,s] *= q[s]/chosen["q"][s]
        elif q[s]:
            donor = min((c for c in candidates if c["q"][s]), key=lambda c: abs(c["q"][s]-q[s]), default=None)
            if donor is not None:hist[:,s] = donor["rows"][:,s]*q[s]/donor["q"][s]
            else:hist[:,s] = q[s]*6/256
            donors.append(s)
    return hist, {"exact_query_vector": bool(np.array_equal(chosen["q"], q)), "row_forward": chosen["forward"],
                  "query_tokens": q.tolist(), "row_query_tokens": chosen["q"].tolist(), "donor_sources": donors,
                  "prefix_l1": float(np.abs(chosen["prefix"]-prefix).sum())}


def cohort_frames(chain, captured, curve, model, service=None):
    by_frame = defaultdict(dict)
    for r in chain["ranks"]:by_frame[r["case"],r["forward"]][r["layer"],r["dp"]] = r
    candidates = defaultdict(list)
    for c in captured:candidates[c["case"]].append(c)
    result = []
    services = {(r['forward'],r['layer'],r['dp']):r['chunks'] for r in service['records']} if service else {}
    for (case, forward), rs in sorted(by_frame.items()):
        if len(rs) != 43*8:raise ValueError("Incomplete cohort")
        hist, alignment = align_histograms(rs, candidates[case])
        points = {k:r["points_ns"] for k,r in rs.items()}
        starts = [p["attention_start"] for (l,s),p in points.items() if l == 0 and p["attention_start"] is not None]
        if not starts:
            starts = [points[0,s]["dispatch_publish"] for s in range(8)]
        origin = min(starts)
        initial = np.array([max(0., ((points[0,s]["attention_start"] or points[0,s]["dispatch_publish"])-origin)/1e6) for s in range(8)])
        attention, gap, publish, reduce, scale, yields, empty,dispatch = [np.zeros((43,8)) for _ in range(8)]
        copy, returns = np.zeros((43,8,8)), np.zeros((43,8,8))
        launch = np.zeros((43,8,4))
        measured_ends, measured_output = np.zeros((43,8)), np.zeros((43,8))
        votes = []
        all_gemm = {s: [tuple(z) for (l,g),r in rs.items() if g == s for group in r["groups"] for z in group["gemm_intervals_ns"]] for s in range(8)}
        for l in range(43):
            active = [s for s in range(8) if points[l,s]["attention_end"] is not None]
            if active and rs[l,active[0]]["layer_type"] == "C4":votes.append(max(active,key=lambda s:points[l,s]["attention_end"]))
            for s in range(8):
                r, pp = rs[l,s], points[l,s]
                a, b = pp["attention_start"], pp["attention_end"]
                intervals = [(max(x,a), min(y,b)) for x,y in all_gemm[s]
                             if a is not None and b is not None and max(x,a) < min(y,b)]
                # Reserve only the observed overlap budget as a yield window;
                # all simulated attention/GEMM segments remain disjoint.
                yields[l,s] = union_ns(intervals)/1e6
                attention[l,s] = max(0., (b-a)/1e6-yields[l,s]) if a is not None and b is not None else 0.
                if l and a is not None:
                    gap[l,s] = max(0., (a-points[l-1,s]["source_output_end"])/1e6)
                publish[l,s] = max(0., (pp["dispatch_publish"]-b)/1e6) if b is not None else .01
                dispatch[l,s] = min(publish[l,s],sum(r['kernel_residency_union_ms'].get(x,0) for x in ('source_pack','publish')))
                measured_ends[l,s] = ((b or pp["dispatch_publish"])-origin)/1e6
                measured_output[l,s] = (pp["source_output_end"]-origin)/1e6
                last_return = max(rs[l,o]["return_end_by_source_ns"].get(str(s), pp["source_output_end"]) for o in range(8))
                reduce[l,s] = max(0., (pp["source_output_end"]-last_return)/1e6)
            for o in range(8):
                r = rs[l,o]
                groups = r["groups"]
                costs, modeled, empty_costs, group_intervals = [], [], [], []
                for g in groups:
                    rows = hist[l,g["sources"],o*32:(o+1)*32].sum(axis=0)
                    elapsed = max(0., (g["scatter_end_ns"]-g["w13_start_ns"])/1e6)
                    if rows.sum():
                        costs.append(elapsed);modeled.append(curve.cost(rows))
                        group_intervals.append((g["w13_start_ns"],g["scatter_end_ns"]))
                    else:empty_costs.append(min(.15,elapsed))
                    ready, start = g["transport_ready_ns"], g["w13_start_ns"]
                    occupied = [z for x in groups for z in x["gemm_intervals_ns"]]
                    if points[l,o]["attention_start"] is not None:
                        occupied.append((points[l,o]["attention_start"],points[l,o]["attention_end"]))
                    occupied = [(max(a,ready),min(b,start)) for a,b in occupied if max(a,ready)<min(b,start)]
                    launch[l,o,g["group_id"]//2] = max(0., (start-ready-union_ns(occupied))/1e6)
                    for s in g["sources"]:
                        copy[l,o,s] = max(0., (r["copy_end_by_source_ns"][str(s)]-points[l,s]["dispatch_publish"])/1e6)
                        returns[l,o,s] = max(0., (r["return_end_by_source_ns"][str(s)]-g["scatter_end_ns"])/1e6)
                scale[l,o] = max(.01, (union_ns(group_intervals)/1e6-.3*len(costs))/sum(modeled)) if sum(modeled) else 1.
                empty[l,o] = statistics.median(empty_costs) if empty_costs else .02
        source = Counter(votes).most_common(1)[0][0] if votes else 0
        layer_sources = [max((s for s in range(8) if rs[l,s]['active_prefill']),key=lambda s:measured_ends[l,s],default=source) for l in range(43)]
        eligible = [sum(rs[l,s]['active_prefill'] for s in range(8)) >= 2 and rs[l,0]['layer_type'] != 'C0' for l in range(43)]
        measured_critical = np.array([measured_output[l,s]-measured_ends[l,s] for l,s in enumerate(layer_sources)])
        chunks = [[services.get((forward,l,s),[]) for s in range(8)] for l in range(43)] if service else None
        if chunks:
            for l in range(43):
                for s in range(8):
                    if chunks[l][s]:attention[l,s] = sum(x[1] for x in chunks[l][s])
        result.append(Frame(case,forward,[rs[l,0]["layer_type"] for l in range(43)],hist,attention,initial,gap,publish,copy,returns,reduce,scale,
                            predicted_cost({s:rs[0,s] for s in range(8)},model),source,
                            float(measured_output[-1].max()), measured_critical, measured_ends,
                            yields,launch,empty,{"alignment":alignment,"reference_outputs":measured_output.tolist(),
                                               "duration_scope":"first main-layer attention to final main-layer output, all eight ranks",
                                               "actual_source_by_layer":layer_sources,"eligible_layers":eligible,
                                               "prefill_sources":[rs[0,s]['active_prefill'] for s in range(8)]},chunks,dispatch))
    return result


def transfer_functions(frames):
    """Frozen cohort functions; never fit to AgentX completion timestamps."""
    out = {}
    for typ in ("C0","C4","C128"):
        selected = [(f,l) for f in frames for l,t in enumerate(f.layer_types) if t == typ]
        out[typ] = {}
        for name in ("gap","publish","reduce","scale","returns","copy","empty_cost","dispatch"):
            vals = []
            for f,l in selected:
                v = getattr(f,name)[l]
                if name in ("gap","publish","reduce"):
                    active = f.rows[l].sum(axis=1) > 6
                    vals.extend(v[active].ravel())
                else:vals.extend(v.ravel())
            out[typ][name] = float(np.median(vals))
    return out


def agentx_frames(captured, model, functions, curve):
    out = []
    for c in captured:
        if not c["case"].startswith("agentx64"):continue
        rs, ends, types = c["ranks"], c["ends"], c["types"]
        active = np.isfinite(ends[0])
        prefill = np.array([rs[s]['mode'] in ('EXTEND','MIXED') and sum(rs[s].get('extend_lens') or [])>0 for s in range(8)])
        if not prefill.any():continue
        attention, gap, publish, reduce, scale, empty,dispatch = [np.zeros((43,8)) for _ in range(7)]
        copy, returns = np.zeros((43,8,8)), np.zeros((43,8,8))
        constraints = []
        for l,typ in enumerate(types):
            ff = functions[typ]
            for s in range(8):
                est = estimate_attention(feature(rs[s],typ),model)
                attention[l,s] = est["cost_ms"] if est and active[s] else 0.
                # Observed interval is only an upper bound, never a residual
                # forcing function injected into each layer or output timestamp.
                if l and active[s]:
                    bound = max(0., ends[l,s]-ends[l-1,s])
                    if attention[l,s] > bound:
                        constraints.append([l,s,attention[l,s],bound])
                        attention[l,s] = bound
                gap[l,s] = ff["gap"] if active[s] and l else 0.
                publish[l,s] = ff["publish"] if active[s] else .01
                dispatch[l,s]=min(publish[l,s],ff['dispatch'])
                reduce[l,s] = ff["reduce"] if active[s] else .015
            scale[l] = ff["scale"]
            empty[l] = ff["empty_cost"]
            copy[l] = ff["copy"]
            returns[l] = ff["returns"]
        first_start = np.where(active,ends[0]-attention[0],np.inf)
        origin = float(first_start.min())
        initial = np.where(active,first_start-origin,0.)
        votes = [int(max(np.flatnonzero(prefill),key=lambda s:ends[l,s])) for l,t in enumerate(types) if t == "C4"]
        source = Counter(votes).most_common(1)[0][0]
        observed_span = float(np.nanmax(ends[-1])-np.nanmin(ends[0]))
        # First attention and final MoE are reconstructed from independent cohort
        # functions, not observed. Keep these explicit in calibration diagnostics.
        ff=functions[types[-1]]
        transport_tail=ff['publish']+ff['copy']+ff['returns']+ff['reduce']
        tail_min,tail_max=0.,0.
        for o in range(8):
            costs=[]
            for pair in range(4):
                values=c['rows'][-1,pair*2:pair*2+2,o*32:(o+1)*32].sum(axis=0)
                costs.append(ff['scale']*curve.cost(values)+.3 if values.sum() else ff['empty_cost'])
            tail_min=max(tail_min,costs[int(np.nanargmax(ends[-1]))//2]+transport_tail)
            tail_max=max(tail_max,sum(costs)+transport_tail)
        tail=(tail_min+tail_max)/2
        out.append(Frame(c["case"],c["forward"],types,c["rows"],attention,initial,gap,publish,copy,returns,reduce,scale,
                         predicted_cost(rs,model),source,observed_span+float(attention[0,active].min())+tail,None,ends-origin,
                         None,np.zeros((43,8,4)),empty,
                         {"observed_attention_span_ms":observed_span,"estimated_boundary_ms":float(attention[0,active].min())+tail,
                          "actual_source_by_layer":[int(max(np.flatnonzero(prefill),key=lambda s:ends[l,s])) for l in range(43)],
                          "eligible_layers":[int(prefill.sum())>=2 and t!='C0' for t in types],
                          "prefill_sources":prefill.tolist(),
                          "query_tokens":c['q'].tolist(),
                          "attention_duration_constraints":constraints,"reference_kind":"AgentX attention-end span + estimated boundary; not measured final output"},dispatch=dispatch))
    return out


def file_digest(path):
    path = Path(path)
    return {"path":str(path), "sha256":hashlib.file_digest(path.open("rb"),"sha256").hexdigest(), "bytes":path.stat().st_size}


def parameters_from_measurements(report):
    if not report['complete'] or not report['audited_environment_qualified']:
        raise ValueError('Weight-fetch measurement is not qualified')
    def cell(condition,topology):
        matches=[r for r in report['results'] if r['condition']==condition and r['topology']==topology and r['experts']==32]
        if len(matches)!=1:raise ValueError('Expected one qualified 32-expert bandwidth cell')
        return matches[0]
    idle=cell('idle','partition');inbound=cell('idle','one');overlap=cell('dispatch','partition')
    return Parameters(fetch_bandwidth=idle['GB_s']['p50']*1e6,inbound_bandwidth=inbound['GB_s']['p50']*1e6,
                      overlap_bandwidth=overlap['GB_s']['p50']*1e6,communication_multiplier=1+overlap['work_slowdown_percent']/100)
