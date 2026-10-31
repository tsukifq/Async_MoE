#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from profiler.async_chain import compare_controls


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes())


def main():
    p=argparse.ArgumentParser(description='Compare only exact observed request/chunk frontiers')
    p.add_argument('control',type=Path);p.add_argument('candidate',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args()
    if args.output.exists():p.error('Use a fresh output')
    result=compare_controls(read(args.control),read(args.candidate))
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':main()
