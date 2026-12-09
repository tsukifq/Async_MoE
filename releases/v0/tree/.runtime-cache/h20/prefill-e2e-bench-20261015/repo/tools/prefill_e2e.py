#!/usr/bin/env python3
"""Prefill-only end-to-end benchmark: public SGLang vs AsyncMoE under gateway DP routing policies.

  build-workload  freeze sessions, exact tokens and the fixed-interval request order (CPU only)
  resequence      new frozen order (active roots, min gap) over an existing workload's tokens
  import-arm      turn a candidate's recorded docker command into an arm spec
  plan            print the block/arm/cell plan and the wall-clock estimate
  run             run one arm-block (one server lifetime, all cells of the block)
  run-all         run every arm-block of the plan in order, skipping completed ones
  report          validity, per-cell metrics and paired comparison

See docs/PREFILL_E2E_BENCHMARK.md for the protocol.
"""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from benchmarks.prefill_e2e import campaign as cp  # noqa: E402
from benchmarks.prefill_e2e import workload as wl  # noqa: E402

# Value-taking docker-run options seen in the project's recorded launch commands.
DOCKER_VALUE_OPTS = {'--name', '--label', '--gpus', '--shm-size', '--ulimit', '--user', '-p', '-v', '-e',
                     '--network', '--ipc', '--entrypoint', '-w', '--cpus'}
# Per-run diagnostic directories: rewritten to live under the benchmark run directory.
RUN_DIR_ENV = ('ASYNCEP_FORWARD_TIMING_DIR', 'ASYNCEP_DG_RECEIPT_DIR', 'ASYNCEP_REQUEST_TRACE_DIR',
               'ASYNCEP_EXPERT_ROWS_DIR', 'ASYNCEP_SCHEDULING_DIR')


def find_command(value):
    if isinstance(value, list) and value[:2] == ['docker', 'run']:
        return value
    children = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    for child in children:
        found = find_command(child)
        if found:
            return found
    return None


def parse_docker(cmd):
    i, mounts, env = 2, {}, {}
    while i < len(cmd) and cmd[i].startswith('-'):
        opt = cmd[i]
        if opt in DOCKER_VALUE_OPTS:
            value = cmd[i+1]
            if opt == '-v':
                host, rest = value.split(':', 1)
                mounts[host] = rest
            elif opt == '-e':
                k, v = value.split('=', 1)
                env[k] = v
            i += 2
        else:
            i += 1
    image, python = cmd[i], cmd[i+1]
    if cmd[i+2:i+4] != ['-m', 'sglang.launch_server']:
        raise ValueError('Expected "<python> -m sglang.launch_server" after the image')
    return image, python, mounts, env, cmd[i+4:]


def split_flags(args):
    out, i = {}, 0
    while i < len(args):
        if not args[i].startswith('--'):
            raise ValueError(f'Unexpected positional server argument {args[i]}')
        if i+1 < len(args) and not args[i+1].startswith('--'):
            out[args[i]] = args[i+1]
            i += 2
        else:
            out[args[i]] = None
            i += 1
    return out


def host_path(container, mounts):
    best = max((h for h, t in mounts.items() if container == t.split(':')[0] or container.startswith(t.split(':')[0].rstrip('/')+'/')),
               key=lambda h: len(mounts[h].split(':')[0]), default=None)
    return None if best is None else best+container[len(mounts[best].split(':')[0]):]


def import_arm(args):
    recorded = json.loads(Path(args.docker_command).read_text())
    cmd = find_command(recorded)
    if not cmd:
        raise ValueError('No "docker run" command list in that file')
    image, python, mounts, env, server_args = parse_docker(cmd)
    pythonpath = env.pop('PYTHONPATH').split(':')
    source_run = service_container_path(Path(args.docker_command).resolve().parent, mounts)
    rewritten = {}
    for key, value in list(env.items()):
        if value.startswith(source_run.rstrip('/')+'/'):
            env[key] = '{run_dir}'+value[len(source_run):]
            rewritten[key] = dict(recorded=value, harness=env[key])
    for key in RUN_DIR_ENV+tuple(args.run_dir_env):
        if key in env and key not in rewritten:
            env[key] = '{run_dir}/diagnostics/'+key.lower()
    common = cp.load(cp.CONFIG/'common.json')
    owned = split_flags(common['server_args'])
    recorded_flags = split_flags(server_args)
    extra, overridden = [], {}
    for flag, value in recorded_flags.items():
        if flag in owned or flag == '--disable-radix-cache':
            if owned.get(flag, 'absent') != value:
                overridden[flag] = dict(recorded=value, harness=owned.get(flag, 'removed'))
        else:
            extra += [flag] + ([] if value is None else [value])
    sources = []
    for entry in pythonpath:
        host = host_path(entry, mounts)
        if host is None:
            continue
        for package in ('sglang', 'deep_ep', 'deep_gemm', 'sgl_kernel'):
            if (Path(host)/package).is_dir():
                sources.append(str(Path(host)/package))
    arm = dict(name=args.name, description=args.description, imported_from=str(Path(args.docker_command).resolve()),
               image=image, python=python, user='1076:1077', mounts=mounts, pythonpath=pythonpath, env=env,
               extra_server_args=extra, source_paths=sources,
               import_receipt=dict(harness_overrides=overridden, run_directory_rewrites=rewritten,
                                   recorded_sha256=wl.sha256_file(args.docker_command)))
    Path(args.output).write_text(json.dumps(arm, indent=1)+'\n')
    print(json.dumps(dict(output=str(args.output), extra_server_args=extra, harness_overrides=overridden,
                          source_paths=sources), indent=1))


def service_container_path(path, mounts):
    from benchmarks.prefill_e2e.service import container_path
    try:
        return container_path(path, mounts)
    except ValueError:
        # Importing an external receipt without a run bind mount remains
        # supported; the legacy explicitly listed diagnostic keys are rewritten.
        return '/__unmapped_original_run__'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build-workload')
    b.add_argument('--source', choices=('agentx', 'sessions'), default='agentx')
    b.add_argument('--agentx-cache', type=Path, default=wl.AGENTX_CACHE)
    b.add_argument('--sessions', type=Path, help='R1/R2/R3 .jsonl.gz from prepare_real_load_sessions.py')
    b.add_argument('--model', type=Path, default=wl.MODEL)
    b.add_argument('--encoder', type=Path, default=wl.ENCODER)
    b.add_argument('--roots', type=int, default=64)
    b.add_argument('--per-root', type=int, default=48, help='max requests per root (trace order, dependency-closed)')
    b.add_argument('--context-cap', type=int, default=262144)
    b.add_argument('--active', type=int, default=32, help='concurrently running roots in the frozen order')
    b.add_argument('--min-gap', type=int, default=17,
                   help='min positions between a request and its dependencies; keep it off multiples of 8')
    b.add_argument('--seed', type=int, default=20261015)
    b.add_argument('--workers', type=int, default=8)
    b.add_argument('--output', type=Path, required=True)
    q = sub.add_parser('resequence', help='new frozen order over an existing workload, no re-rendering')
    q.add_argument('--from', dest='source', type=Path, required=True)
    q.add_argument('--active', type=int, required=True)
    q.add_argument('--min-gap', type=int, required=True)
    q.add_argument('--seed', type=int, default=20261015)
    q.add_argument('--output', type=Path, required=True)
    i = sub.add_parser('import-arm')
    i.add_argument('--docker-command', type=Path, required=True, help='command.json / plan.json written by a launcher')
    i.add_argument('--name', required=True)
    i.add_argument('--description', default='')
    i.add_argument('--run-dir-env', action='append', default=[])
    i.add_argument('--output', type=Path, required=True)
    for name in ('plan', 'run', 'run-all', 'report'):
        s = sub.add_parser(name)
        s.add_argument('--campaign', type=Path, required=True)
        s.add_argument('--arrival', choices=('fixed', 'poisson'))
        s.add_argument('--arrival-seed', type=int, help='first block seed; next block uses seed+1')
        if name == 'run':
            s.add_argument('--block', type=int, required=True)
            s.add_argument('--arm', required=True)
        if name in ('run', 'run-all'):
            s.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if a.cmd == 'build-workload':
        if a.source == 'sessions' and not a.sessions:
            p.error('--sessions is required for --source sessions')
        manifest = wl.build(a)
        print(json.dumps(manifest['stats'], indent=1))
        return
    if a.cmd == 'resequence':
        manifest = wl.resequence(a.source, a.output, active=a.active, min_gap=a.min_gap, seed=a.seed)
        print(json.dumps(manifest['stats'], indent=1))
        return
    if a.cmd == 'import-arm':
        import_arm(a)
        return
    campaign = json.loads(a.campaign.read_text())
    if a.arrival is not None:
        campaign['arrival'] = a.arrival
    if a.arrival_seed is not None:
        campaign['arrival_seed'] = a.arrival_seed
    if a.cmd == 'plan':
        cp.resolve(campaign)
        workload = cp.load_workload(campaign)
        print(json.dumps(dict(blocks=cp.plan(campaign), estimate=cp.estimate(campaign, workload.window[1])), indent=1))
    elif a.cmd == 'run':
        cp.run_arm_block(campaign, a.block, a.arm, dry_run=a.dry_run)
    elif a.cmd == 'run-all':
        for block in cp.plan(campaign):
            for arm in block['arms']:
                if cp.latest_complete(campaign, block['block'], arm) and not a.dry_run:
                    print('SKIP_COMPLETE', block['block'], arm, flush=True)
                    continue
                print('RUN', block['block'], arm, flush=True)
                cp.run_arm_block(campaign, block['block'], arm, dry_run=a.dry_run)
    elif a.cmd == 'report':
        cp.report(campaign)
        print((cp.campaign_dir(campaign)/'report.md').read_text())


if __name__ == '__main__':
    main()
