#!/usr/bin/env python3
"""Plot the largest observed cross-generation lead and its matched control."""
import argparse
import gzip
import json
from pathlib import Path


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    control, candidate, comparison = read(args.control), read(args.candidate), read(args.comparison)
    pairs = {(r['case'], r['candidate_forward'], r['layer']): r for r in comparison['rows']}
    eligible = [r for r in candidate['cross_generation']['rows']
                if (r['case'], r['forward'], r['layer']) in pairs]
    if not eligible:
        raise ValueError('No matched cross-generation observations')
    chosen = max(eligible, key=lambda r:r['lead_before_previous_slow_return_ms'])
    pair = pairs[chosen['case'], chosen['forward'], chosen['layer']]
    colors = ['#2166ac', '#4393c3', '#e08214', '#b35806']
    fig, axes = plt.subplots(2, 1, figsize=(13, 10), constrained_layout=True)
    for axis, result, key, label in zip(axes, [control, candidate], ['control_forward', 'candidate_forward'], ['Fixed 2-source', 'Lane drain, K=3']):
        rows = [r for r in result['ranks'] if r['case'] == pair['case'] and r['forward'] == pair[key] and r['layer'] == pair['layer']]
        origin = min(r['points_ns']['attention_start'] for r in rows if r['active_prefill'])
        offset = lambda value: (value-origin)/1e6
        # Native generation offsets can differ across restarts. Resolve the
        # previous generation using each control rank's actual generation.
        by_generation = {(r['dp'], r['generation']):r for r in result['ranks'] if r['generation'] is not None}
        for row in rows:
            dp = row['dp']; points = row['points_ns']
            if points['attention_start'] is not None:
                a,b = offset(points['attention_start']),offset(points['attention_end'])
                axis.barh(dp, b-a, left=a, height=.48, color='#dddddd', edgecolor='#888888', hatch='///')
            for i,group in enumerate(row['groups'] or []):
                color = colors[i % len(colors)]
                for a,b in group['gemm_intervals_ns']:
                    axis.barh(dp, offset(b)-offset(a), left=offset(a), height=.48, color=color)
                if group['transport_ready_ns'] is not None:
                    axis.plot(offset(group['transport_ready_ns']), dp, marker='v', color=color, ms=4)
            prev = by_generation.get((dp, row['generation']-1)) if row['generation'] is not None else None
            if prev and prev['return_end_by_source_ns']:
                # All previous sources' returns must drain the old slot.
                axis.plot(offset(max(prev['return_end_by_source_ns'].values())), dp, marker='x', color='#333333', ms=6)
            axis.plot(offset(points['source_output_end']), dp, marker='o', color='black', ms=3)
            for api in row['host_apis']:
                if 'EventSynchronize' in api['name']:
                    axis.barh(dp+.32, offset(api['end_ns'])-offset(api['start_ns']), left=offset(api['start_ns']), height=.1, color='#cc3311')
        latest = max(r['points_ns']['dispatch_publish'] for r in rows if r['active_prefill'])
        axis.axvline(offset(latest), color='#aa3377', ls='--', lw=1)
        axis.set(title=f"{label}: {pair['case']}, forward {pair[key]}, layer {pair['layer']}",
                 ylabel='DP / EP rank', yticks=list(range(8)), ylim=(-.65,7.65))
        axis.grid(axis='x', alpha=.2)
    axes[-1].set_xlabel('Milliseconds from earliest active attention kernel start in this layer')
    legend = [Patch(facecolor='#dddddd', hatch='///', label='Attention span (includes gaps)'),
              Patch(facecolor=colors[0], label='W13 / W2 (color per source group)'),
              Line2D([],[],marker='v',color=colors[0],ls='',label='Group copies complete'),
              Line2D([],[],marker='x',color='#333333',ls='',label='Previous generation: last return ends'),
              Line2D([],[],marker='o',color='black',ls='',label='Current source reduce ends'),
              Patch(facecolor='#cc3311',label='Host cudaEventSynchronize'),
              Line2D([],[],color='#aa3377',ls='--',label='Latest active source publishes')]
    fig.legend(handles=legend, loc='outside lower center', ncol=3, fontsize=9)
    fig.suptitle(f"Best observed cross-generation lead: {chosen['lead_before_previous_slow_return_ms']:.3f} ms, rank {chosen['dp']}\nSelected maximum; this is not typical performance",fontsize=12)
    fig.savefig(args.output)
    if args.output.suffix.lower() == '.svg':
        args.output.write_text('\n'.join(line.rstrip() for line in args.output.read_text().splitlines())+'\n')
    print(json.dumps(dict(selection=chosen, matched_pair=pair), indent=2))


if __name__ == '__main__':
    main()
