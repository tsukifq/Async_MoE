"""Exact default7b service, with the same qualified per-arm JIT preseed."""
from benchmarks.prefill_e2e.stage7b_priority_resume import PriorityStageService


class DirectService(PriorityStageService):
    def prepare_cache(self):
        super().prepare_cache()
        if self.arm['name']=='P0' and not self.cache_seed_receipt.get('priority_finished_point_cache'):
            raise ValueError('default P0 cache snapshot mismatch; refuse a different seed')

    def start(self):
        info=super().start()
        if info.get('mem_fraction_static')!=.7 or info.get('swa_full_tokens_ratio')!=.1:
            raise ValueError('default mem0.7/SWA0.1 configuration was not restored')
        return info
