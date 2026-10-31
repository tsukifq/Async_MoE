#!/usr/bin/env python3
"""Archive M1 diagnostics, retain original hashes, and audit every stored byte."""
import argparse,gzip,hashlib,json,shutil,subprocess
from pathlib import Path

def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();records=[]
 def copy(source,destination):
  destination.parent.mkdir(parents=True,exist_ok=True)
  # Recompress full JSONL rows with deterministic headers; preserve decompressed bytes.
  if source.suffix=='.gz':
   decoded=gzip.decompress(source.read_bytes());destination.write_bytes(gzip.compress(decoded,compresslevel=9,mtime=0));logical=hashlib.sha256(decoded).hexdigest()
  elif source.suffix in ['.jsonl','.log']:
   data=source.read_bytes();destination=destination.with_suffix(destination.suffix+'.gz');destination.write_bytes(gzip.compress(data,compresslevel=9,mtime=0));logical=hashlib.sha256(data).hexdigest()
  else:shutil.copyfile(source,destination);logical=None
  records.append({'original':str(source),'original_sha256':sha(source),'stored':str(destination.relative_to(a.output)),
                  'stored_sha256':sha(destination),'stored_bytes':destination.stat().st_size,'decompressed_sha256':logical})
 for name in ['expert-on-v7','expert-off-v4']:
  for file in sorted((a.raw/name).rglob('*')):
   if file.is_file() and file.stat().st_size and file.suffix in ['.json','.jsonl','.gz','.log']:
    copy(file,a.output/'raw'/name/file.relative_to(a.raw/name))
 # Old versions retained as diagnostics, not eligible source-row statistics.
 for name in ['expert-off','expert-on','expert-on-v3','expert-on-v4','expert-on-v5','expert-on-v6']:
  for file in sorted((a.raw/name).rglob('*')):
   if file.is_file() and 'rows' not in file.parts and file.suffix in ['.json','.jsonl','.log']:
    copy(file,a.output/'raw'/name/file.relative_to(a.raw/name))
 for prefix in ['weight-fetch','weight-fetch-compute-long','weight-fetch-dispatch-long']:
  for suffix in ['.json','.log','-gpu-monitor.jsonl','-monitor.json']:
   file=a.raw/(prefix+suffix)
   if file.exists():copy(file,a.output/'raw'/file.name)
 for name in ['bench_weight_fetch.v2.py','run_expert_row_capture.v4.py','run_expert_row_capture.v6.py','run_expert_row_capture.v7.py','hardware.csv','weight-fetch-command.json','elapsed-reader-correctness.json','test_elapsed_reader.py']:
  copy(a.raw/name,a.output/'raw'/name)
 copy(a.raw/'expert-hook-v7/elapsed_time.c',a.output/'raw/elapsed_time.cpp')
 copy(a.raw/'expert-hook-v7/elapsed_time.so',a.output/'raw/elapsed_time.so')
 for version in ['v3','v4','v5','v6','v7']:copy(a.raw/f'expert-hook-{version}/sitecustomize.py',a.output/'raw'/f'expert-hook-{version}.py')
 sources=[]
 source_files=[a.root/'.runtime-cache/h20/source-waves-20261004/runtime/deps/deep_ep/_C.cpython-312-x86_64-linux-gnu.so']
 for module in ['layers/moe/topk.py','layers/moe/hash_topk.py','models/deepseek_v4.py','managers/scheduler.py']:
  source_files.append(a.raw/'sglang/python/sglang/srt'/module)
 for file in source_files:sources.append({'file':str(file),'sha256':sha(file)})
 sg=a.raw/'sglang';revision=subprocess.check_output(['git','-C',str(sg),'rev-parse','HEAD'],text=True).strip();dirty=subprocess.check_output(['git','-C',str(sg),'status','--porcelain'],text=True)
 (a.output/'runtime-source-audit.json').write_text(json.dumps({'sglang_revision':revision,'sglang_worktree_dirty':dirty,'sources':sources,'qualification':'Readonly host-visible paths from frozen launch PYTHONPATH. No runtime code patched; root diagnostics are isolated until services stop.'},indent=2)+'\n')
 (a.output/'artifact-index.json').write_text(json.dumps({'schema':'async-moe-m1-archive-v1','qualification':'Nonformal v2/v3/v4/v5/v6 raw row gzip files remain at indexed runtime paths in expert-row-variation.json. Formal v7 full rows archived here. Gzip recompression preserves exact logical bytes; original and stored file hashes differ by design.','raw_files':records},indent=2)+'\n')
 for r in records:
  file=a.output/r['stored'];assert sha(file)==r['stored_sha256']
  if r['decompressed_sha256']:assert hashlib.sha256(gzip.decompress(file.read_bytes())).hexdigest()==r['decompressed_sha256']
 print('Verified',len(records),'archived files',sum(r['stored_bytes'] for r in records),'bytes')
if __name__=='__main__':main()
