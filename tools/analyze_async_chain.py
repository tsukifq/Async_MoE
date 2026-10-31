#!/usr/bin/env python3
"""Analyze public or streaming DP+EP Nsight SQLite with explicit batch tags."""
import argparse
import gzip
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from profiler.async_chain import analyze


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--model-config',type=Path,required=True)
    p.add_argument('--context',type=Path,help='Audited source-copy order and historical grouping, with evidence')
    p.add_argument('--attention-cost-model',type=Path,help='Frozen independent prefix/query/layer-type calibration')
    p.add_argument('--request-prefix',default='capture/')
    p.add_argument('--ep-size',type=int,default=8)
    p.add_argument('--allow-partial',action='store_true')
    args=p.parse_args()
    if args.output.exists():p.error('Use a fresh output file')
    config=json.loads(args.model_config.read_text())
    selected={k:config[k] for k in ('hidden_size','moe_intermediate_size','n_routed_experts','num_hidden_layers','compress_ratios')}
    selected.update(ep_size=args.ep_size,dp_size=args.ep_size)
    context=json.loads(args.context.read_text()) if args.context else {}
    if args.attention_cost_model:context['attention_cost_model']=json.loads(args.attention_cost_model.read_text())
    result=analyze(args.trace,selected,context=context,request_prefix=args.request_prefix,allow_partial=args.allow_partial,
                   progress=lambda s:print(s,file=sys.stderr,flush=True))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(result,separators=(',',':')).encode()
    args.output.write_bytes(gzip.compress(raw,mtime=0) if args.output.suffix=='.gz' else raw)
    print(json.dumps(dict(qualification=result['qualification'],summaries=result['summaries']),indent=2))


if __name__=='__main__':main()
