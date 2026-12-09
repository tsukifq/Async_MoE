"""Tuned-cache reports compare measurements to full-KV and default measurements."""
import json
from pathlib import Path

from benchmarks.prefill_e2e.stage7b_swa_report import build as swa_build


def extra(metric_path, defaults):
    data=swa_build(metric_path)
    policy=data['policy']
    default=defaults.get(policy)
    return dict(actual_pools=data['pools'],SWA=data['SWA'],temporal_hits=data['temporal_hits'],
        full_KV_reference=data['models'].get('full_KV'),
        default_configuration_reference=default,
        default_SWA_approx_not_a_tuned_prediction=True,
        source=data['source'],measured_hit_ratio=data['cache_hit_ratio'])


def markdown(values):
    fmt=lambda v:'—' if v is None else f'{v:.6f}'
    lines=['','按agent前缀复用场景调大缓存容量，偏离公版默认（用户10-20决定）。',
        '默认测量只作参考，不用于新配置选档。0.1比例下的近似SWA预测不外推到0.3配置。','',
        '|臂|路由|RPS|实测命中|全量KV模型|默认配置@0.5实测|实际full KV|逐DP SWA容量|',
        '|---|---|---:|---:|---:|---:|---:|---|']
    for arm,policy,rps,value in values:
        default=value['default_configuration_reference']
        lines.append('|'+ '|'.join([arm,policy,str(rps),fmt(value['measured_hit_ratio']),
            fmt(value['full_KV_reference']),fmt(default['cache_hit_ratio'] if default else None),
            str(value['actual_pools']['full_KV_tokens']),json.dumps(value['actual_pools']['SWA_tokens_per_DP'])])+'|')
        lines+=['',f'{arm} {policy}@{rps}：逐DP SWA可淘汰token min / p50 / max：`'+json.dumps({
            d:{k:r['swa_evictable_tokens'][k] for k in ('min','p50','max')}
            for d,r in value['SWA']['per_DP'].items()})+'`。']
    lines+=['','SWA空闲/活跃使用/利用率的完整分布见report.json。独立SWA淘汰次数与tombstone次数不可得，记null；总计数及BlockRemoved无法还原这些次数。','']
    return '\n'.join(lines)
