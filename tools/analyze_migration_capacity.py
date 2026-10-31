#!/usr/bin/env python3
import argparse,gzip,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from profiler.migration_capacity import analyze,kernel_indices


def save(path,value):
    payload=json.dumps(value,separators=(',',':')).encode()
    if path.suffix=='.gz':
        with gzip.GzipFile(filename=str(path),mode='wb',mtime=0) as f:f.write(payload)
    else:path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--chain',required=True,type=Path);p.add_argument('--sqlite',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--arm',required=True);a=p.parse_args()
    chain=json.load(gzip.open(a.chain));sha=hashlib.file_digest(a.sqlite.open('rb'),'sha256').hexdigest()
    if sha!=chain['trace_sha256']:raise ValueError('Trace provenance mismatch')
    print('Loading all kernels',a.arm,flush=True);indices,counts=kernel_indices(a.sqlite,chain['qualification']['gpu_to_dp'])
    result=analyze(chain,indices);a.output.mkdir(parents=True,exist_ok=True)
    provenance={'chain_sha256':hashlib.file_digest(a.chain.open('rb'),'sha256').hexdigest(),'trace_sha256':sha,'kernel_counts':counts,
                'source_revision':'9051099','diagnostic_runtime_context':{k:v for k,v in chain['context'].items() if k!='attention_cost_model'},
                'percentiles':'floor(p*(n-1))'}
    for k,v in result.items():save(a.output/(a.arm+'-'+k+('.json.gz' if k in ['capacity','drift'] else '.json')),{'provenance':provenance,'result':v})
    print(a.arm,'coverage',result['capacity']['coverage_ratio_lower_bound'],'bounds',result['bounds']['summary'],'lead',result['drift']['lead_layers'],flush=True)

if __name__=='__main__':main()
