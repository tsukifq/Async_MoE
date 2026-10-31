"""Opt-in allocator counters on /server_info; no forward hook or CUDA sync."""
import functools
import importlib.abc
import importlib.machinery
import os
import sys


def install(module):
    original = module.Scheduler.get_internal_state

    @functools.wraps(original)
    def get_internal_state(self, request):
        import torch
        result = original(self, request)
        stats = torch.cuda.memory_stats()
        result.internal_state['async_gate_allocator'] = {
            'pid': os.getpid(), 'dp_rank': self.ps.dp_rank,
            'num_alloc_retries': stats['num_alloc_retries'],
            'num_ooms': stats['num_ooms'],
            'allocated_bytes': stats['allocated_bytes.all.current'],
            'reserved_bytes': stats['reserved_bytes.all.current'],
        }
        return result

    module.Scheduler.get_internal_state = get_internal_state


class Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        install(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != 'sglang.srt.managers.scheduler':
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None:
            spec.loader = Loader(spec.loader)
        return spec


if os.environ.get('ASYNCEP_GATE_ALLOCATOR') == '1':
    sys.meta_path.insert(0, Finder())
