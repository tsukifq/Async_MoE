"""Three-arm paired reports; invalid RPS cells never count as latency wins."""
import json
from benchmarks.prefill_e2e import analysis


def render(block, raw):
    ratios, route_ratios = {}, {}
    lines = [f'# Gateway Poisson7b block{block}', '',
             '真实gateway，冻结多轮AgentX序列、相同泊松过程。只使用窗口内请求；held>1%或容量中止不报告延迟收益。', '',
             '|路由|RPS|臂|有效|GPU ms/1k|TTFT GM|p50|p90|p99|命中率|actual/theory|held|GPU forwards|',
             '|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    window = next(iter(raw['P0']['cells'].values())).get('window_receipt')
    if window:
        lines[2:2] = [f"实际测量窗口 {window['actual']}，{window['measured']['requests']} 条，"
            f"{window['measured']['roots']} 个root；prompt中位 {window['measured']['prompt_tokens_median']:.0f}，"
            f"为完整窗口的 {window['prompt_median_over_full']:.3f}。只覆盖前32个会话，尚未发生会话替换。", '']
    for key in raw['P0']['cells']:
        ratios[key] = {}
        for arm in ('P0', 'FG', 'L2-4s'):
            m = raw[arm]['cells'][key]
            fmt = lambda x: f'{x:.6f}' if x is not None else '—'
            lines.append('|'+ '|'.join([m['policy'], str(m['rps']), arm, str(m['valid']),
                fmt(m['native_GPU']['GPU_ms_per_1k_uncached']), fmt(m['latency_geomean_s']),
                fmt(m['latency_s'].get('p50')), fmt(m['latency_s'].get('p90')), fmt(m['latency_s'].get('p99')),
                fmt(m['cache_hit_ratio']), fmt(m['actual_over_theoretical_hit']), fmt(m['held_fraction']),
                str(m['native_GPU']['wholly_window_forwards'])])+'|')
        for top, bottom in (('FG', 'P0'), ('L2-4s', 'P0'), ('L2-4s', 'FG')):
            a, b = raw[top]['cells'][key], raw[bottom]['cells'][key]
            pair = analysis.pair(b, a)
            ga, gb = a['native_GPU']['GPU_ms_per_1k_uncached'], b['native_GPU']['GPU_ms_per_1k_uncached']
            valid = bool(pair and pair['valid'] and not a['saturated'] and not b['saturated'])
            ratios[key][top+'/'+bottom] = dict(valid=valid, TTFT_paired_GM=pair['ratio'] if valid else None,
                GPU_ratio=ga/gb if valid and ga and gb else None,
                reason=None if valid else 'invalid/held/saturated point; no latency win claim')
    for arm in raw:
        route_ratios[arm] = {}
        for key, m in raw[arm]['cells'].items():
            base = raw[arm]['cells']['round_robin@'+format(m['rps'], 'g')]
            pair = analysis.pair(base, m)
            ga, gb = m['native_GPU']['GPU_ms_per_1k_uncached'], base['native_GPU']['GPU_ms_per_1k_uncached']
            valid = bool(pair and pair['valid'] and not m['saturated'] and not base['saturated'])
            route_ratios[arm][key] = dict(valid=valid, TTFT_paired_GM=pair['ratio'] if valid else None,
                GPU_ratio=ga/gb if valid and ga and gb else None)
    lines += ['', '块内比值：', '', '```json', json.dumps(ratios, indent=1), '```', '',
              '同臂路由相对round_robin：', '', '```json', json.dumps(route_ratios, indent=1), '```', '',
              '逐DP请求/新token/命中率/忙碌比例、KV事件、held时长、offered tokens/s、原始forward和request路径见report.json。',
              '只有一块时不声称跨重启重复性、不计算请求级伪置信区间。P0保留BM128/原补齐/8连接，FG/L2为BM64/32连接；连接数影响未拆分。', '']
    return dict(block=block, raw=raw, ratios=ratios, within_arm_route_ratios=route_ratios, markdown='\n'.join(lines))
