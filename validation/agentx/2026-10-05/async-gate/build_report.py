#!/usr/bin/env python3
"""Build the gate report/figure from frozen ledgers; never contact a server."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from benchmarks.common.async_gate import soak_verdict, burst_verdict


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    b, out = args.raw, args.output
    soak = b / 'fixed2/soak'
    ledger = rows(soak / 'requests.jsonl')
    gpu = rows(soak / 'gpu-monitor.jsonl')
    resources = rows(soak / 'resources.jsonl') + [read(soak / 'final-resources.json')]
    summary = read(soak / 'summary.json')
    verdict = soak_verdict(ledger, summary['window_s'], gpu, resources, read(soak / 'gpu-monitor.json'))
    burst = burst_verdict(rows(b / 'public/burst/requests.jsonl'), rows(b / 'fixed2/burst/requests.jsonl'))
    burst['checks']['environment_qualified'] = all(read(b / arm / 'burst/gpu-monitor.json')['qualified']
                                                  for arm in ('public', 'fixed2'))
    burst['passed'] = all(burst['checks'].values())
    frozen = read(b / 'verdict.json')
    assert frozen['soak'] == verdict and frozen['burst'] == burst, 'Offline verdict must exactly reproduce the runner.'
    result = {'passed': verdict['passed'] and burst['passed'], 'soak': verdict, 'burst': burst}
    (out / 'verdict.json').write_text(json.dumps(result, indent=2) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    axes[0].scatter([r['planned_send_s'] / 60 for r in ledger],
                    [r['latency_s'] for r in ledger], s=5, alpha=.35, label='Request latency')
    full_windows = [w for w in verdict['five_minute_windows'] if w['end_s'] - w['begin_s'] == 300]
    axes[0].plot([(w['begin_s'] + w['end_s']) / 120 for w in full_windows],
                 [w['latency_geomean_s'] for w in full_windows], color='black', marker='o',
                 label='5 min geometric mean')
    last = verdict['last_window']
    axes[0].scatter([(last['begin_s'] + last['end_s']) / 120], [last['latency_geomean_s']],
                    color='crimson', marker='s', s=45, label='Final acceptance window')
    axes[0].set(ylabel='Verified stream latency (s)',
                title=f"Fixed 2-source: {len(ledger)} requests, 0.5 RPS; final/initial drift {verdict['latency_drift_percent']:+.2f}%")
    axes[0].legend(fontsize=8)
    for index in range(8):
        points = [(s['time_s'] / 60, g['memory_used_mib'] / 1024)
                  for s in gpu if 'error' not in s for g in s['gpus'] if g['index'] == index]
        axes[1].plot([p[0] for p in points], [p[1] for p in points], lw=.8, label=f'GPU {index}')
    axes[1].set(xlabel='Time since load start (min)', ylabel='GPU memory used (GiB)',
                title=f"GPU memory; allocator retry max = {verdict['allocator_retry_max']}")
    axes[1].legend(ncol=4, fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(out / 'soak.svg'); fig.savefig(out / 'soak.png', dpi=150)
    plt.close(fig)

    lines = [
        '# 异步基础门槛：固定 2-source', '',
        f"按 [2026-10-05 新计划](gate-plan.md) 执行，补充门槛结果：**{'通过' if result['passed'] else '未通过'}**。",
        '基础配置采用 formal 的固定 2-source；未启用 lane 或优先级实验。已有正确性、机制、到达率和单请求证据保留，不重做 GPU 实验。', '',
        '## 新测的结果', '',
        '| 检查 | 结果 | 门槛 |', '|---|---:|---|',
        f"| 连续发送 | {ledger[-1]['actual_send_s'] - ledger[0]['actual_send_s']:.2f} 秒，{len(ledger)} 请求 | ≥1800 秒 |",
        f"| 请求状态 | {verdict['statuses']} | 全部完成，0 错误/超时 |",
        f"| 首 5 分钟延迟几何均值 | {verdict['first_window']['latency_geomean_s']:.6f} s | 与尾窗比较 |",
        f"| 尾 5 分钟延迟几何均值 | {last['latency_geomean_s']:.6f} s | 首尾请求顺序完全相同 |",
        f"| 首尾漂移 | {verdict['latency_drift_percent']:+.3f}% | 绝对差 ≤3% |",
        f"| allocator retry | {verdict['allocator_retry_max']}，8 DP 均采集 | 0 |",
        f"| GPU 显存持续增长检查 | {verdict['checks']['gpu_memory_no_sustained_growth']} | 后期窗口无持续增长 |",
        f"| RSS，首/尾/最大 | {verdict['rss_kib_first']/1024:.1f} / {verdict['rss_kib_last']/1024:.1f} / {verdict['rss_kib_max']/1024:.1f} MiB | 记录走势 |",
        f"| wide-long burst 公版延迟几何均值 | {burst['public_latency_geomean_s']:.6f} s | 8 条同时提交 |",
        f"| wide-long burst fixed2 延迟几何均值 | {burst['fixed2_latency_geomean_s']:.6f} s | 同一组 8 条 |",
        f"| burst fixed2 相对公版变化 | {burst['fixed2_regression_percent']:+.3f}% | ≤+3% |", '',
        '![Soak 延迟与每卡显存](soak.svg)', '',
        '0.5 RPS 固定间隔循环回放冻结 AgentX64，radix 关闭，输出 1 token。发送窗 1836 秒，最后一次计划发送在 1834 秒；首尾窗分别为 0–300、1536–1836 秒，包含相同顺序的 150 条请求，不在循环之间重启或清缓存。', '',
        'DP8+EP8、global chunk 32768/per-DP 4096、graphs 关闭，镜像及参数与 formal 原样对齐。仅增加 owned 容器名字和 opt-in allocator 查询 hook；该 hook 只扩展 `/server_info` 的 CPU allocator counters，不包装 forward、不增加 CUDA 同步、事件或张量回读。GPU monitor 每秒，allocator/RSS 每 30 秒，最终再取累计计数。', '',
        '显存判定预先设定为后期 5 分钟中位数连续上涨且净增超过 64 MiB，或最后三个完整后期窗口持续上涨超过 64 MiB时失败；缺失样本或环境异常也失败。完整每卡时间序列和窗口中位数保留，不能由此排除更小、更慢的泄漏。', '',
        'burst 先完成同样的 formal warmup 和 wide-long warmup，再测量一块。8 条请求必须在 100 ms 内提交，主指标为 actual send 到验证完 usage/SSE DONE 的延迟几何均值。只用于 3% 回退门槛；不把单块结果称为精确性能提升。', '',
        '## 复用证据与迁移输入', '',
        (f"本轮 soak 未通过。首尾漂移 {verdict['latency_drift_percent']:+.3f}%，请求状态 {verdict['statuses']}，allocator retry 最大值 {verdict['allocator_retry_max']}；成功完成请求或内存稳定不能抵消其他检查的失败。附加队列和逐循环诊断见 `soak-diagnosis.json`（如存在）。"
         if not verdict['passed'] else ''), '',
        ('固定的 64 请求循环是 DP8 的整数倍，round-robin 可能反复将同一批长请求分给同一 DP。原因需通过队列记录、干预或同样长时间的公版对照来区分可持续到达率、负载分配和异步运行时的影响。保留失败判定，不改 3% 门槛、不丢弃首窗、不用内存稳定代替延迟稳定；本轮不转入迁移实现。'
         if not result['passed'] else ''), '',
        '`reused-evidence.json` 保存已有 0.25/0.375/0.5、单请求和 full-wave 对照的源文件哈希、原统计量和重复块数。原报告的统计资格保留；新计划采用基础回退门槛，未重新宣称 1% 级别的精确结论。', '',
        '阶段 A 的 fixed2/lane `summary.json` 已补 `migration_input`，可独立重算。整组 queued GEMM 与截取到 S 组启动前的实际 GEMM 区间分别统计；口径和数字见 `migration-input.json`。当前输入按所附 reproducer 得到 fixed2 queued GEMM p50=2.201264 ms，不能直接复现计划背景引用的 1.63/3.46 ms，未用这些估计作为 gate。', '',
        '权重实际尺寸见 `migration-preflight.json`，下一阶段的 fetch/分担路径和 microbenchmark 设计见 [migration-next.md](migration-next.md)。本轮没有启用迁移，不能声称已获得迁移收益或通过多代迁移压力检查。', '',
        '## 复现', '', '```bash',
        'python tools/run_async_gate.py --project-root /home/o_qinjin/Async_MoE --run-id UNIQUE_ID',
        '# 先检查 dry-run plan.json，再使用新的 UNIQUE_ID 加 --run 执行。',
        'python validation/agentx/2026-10-05/async-gate/build_report.py --raw /path/to/gate-run',
        'python -m pytest -q tests/unit/test_async_gate.py tests/unit/test_async_chain.py', '```', '',
        '服务命令、ledger、GPU/allocator/RSS 采样、summary/verdict 与启动脚本源码已归档。原始 server log、完整 metrics 和运行时位置由 `artifact-index.json` 的大小与 SHA256 标识；保留运行时脚本的启动版本。主仓库验证目录在 GPU 服务停止后提交。', '',
    ]
    (out / 'README.md').write_text('\n'.join(lines))
    print(json.dumps({'passed': result['passed'], 'soak_drift_percent': verdict['latency_drift_percent'],
                      'burst_change_percent': burst['fixed2_regression_percent']}))


if __name__ == '__main__':
    main()
