#!/usr/bin/env python3
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from profiler.async_chain import fit_attention_cost


def main():
    p=argparse.ArgumentParser(description='Freeze an offline prefix/query/layer-type predictor from attention analysis')
    p.add_argument('analysis',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    if a.output.exists():p.error('Use a fresh output')
    x=json.loads(gzip.decompress(a.analysis.read_bytes()) if a.analysis.suffix=='.gz' else a.analysis.read_bytes())
    model=fit_attention_cost(x['samples'],dict(analysis=str(a.analysis.resolve()),
        analysis_sha256=hashlib.sha256(a.analysis.read_bytes()).hexdigest(),trace_sha256=x['trace_sha256']))
    a.output.write_text(json.dumps(model,indent=2)+'\n')
    print(len(model['bins']),'calibration bins')


if __name__=='__main__':main()
