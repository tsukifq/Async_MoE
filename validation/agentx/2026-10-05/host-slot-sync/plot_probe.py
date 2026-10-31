import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
w=Path(__file__).resolve().parent
fig,axes=plt.subplots(2,1,figsize=(10,5),sharex=False,layout='constrained')
for ax,name,title in zip(axes,['host','lane'],['Host slot wait','GPU lane reuse, K=3']):
 data=json.loads((w/f'probe-{name}-kernel-analysis.json').read_text())
 rows={r['generation']:r for r in data['rows'] if r['gpu']==0}
 origin=min(rows[g]['w13_start_ns'] for g in range(4,10))
 for g in range(4,10):
  slow=rows[g+1]
  a=(slow['previous_slow_w13_start_ns']-origin)/1e6
  b=(slow['previous_slow_return_end_ns']-origin)/1e6
  ax.plot([a,b],[g,g],color='#dc8b33',lw=6,alpha=.65,label='Slow group W13 start to lane 7 return end' if g==4 else None)
  x=(rows[g]['w13_start_ns']-origin)/1e6
  ax.scatter(x,g,color='#1768ac',marker='>',s=65,zorder=3,label='Early group actual W13 start' if g==4 else None)
 ax.set(title=title,ylabel='Generation',xlabel='GPU time relative to first shown early W13 (ms)',yticks=range(4,10))
 ax.grid(axis='x',alpha=.2);ax.invert_yaxis()
axes[0].legend(loc='upper right',fontsize=8)
fig.suptitle('Controlled source 7 skew: actual kernels on GPU 0\nOrange interval includes compute and return; this is a mechanism test, not service throughput',fontsize=11)
fig.savefig(w/'early-source-kernel-timeline.svg')
fig.savefig(w/'early-source-kernel-timeline.png',dpi=160)
