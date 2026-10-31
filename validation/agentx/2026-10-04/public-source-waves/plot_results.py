"""Create a shareable figure from archived measurements, with no timing inference."""
from pathlib import Path
import gzip,json,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent
report=json.loads((BASE/'report.json').read_text())
a=report['cohort']['arms']['baseline']['runs'];b=report['cohort']['arms']['candidate']['runs']
traces={arm:json.loads(gzip.decompress((BASE/f'traces/{arm}/analysis.json.gz').read_bytes())) for arm in ('public','asyncep')}
colors=['#4263eb','#008d80']
fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
ax=axes[0]
for i,(x,y) in enumerate(zip(a,b)):
    ax.plot([0,1],[x['latency_geomean_s'],y['latency_geomean_s']],color='#a1a8b3',lw=1,zorder=1)
    ax.scatter([0,1],[x['latency_geomean_s'],y['latency_geomean_s']],c=colors,s=40,zorder=2)
ax.set_xticks([0,1],['Tuned public','AsyncEP / 2 sources'])
ax.set_xlim(-.4,1.4);ax.set_ylabel('Request latency geometric mean (s)')
ax.set_title('24-request AgentX cohort, 0.5 req/s\n5 independent paired restarts')
ax.grid(axis='y',alpha=.2)
ax=axes[1]
keys=['w13','w2','activation_quant','input_layout','output_layout']
labels=['W13 (sum)','W2 (sum)','Activation / quant (sum)','Input layout (sum)','Output layout (sum)']
for j,arm in enumerate(('public','asyncep')):
    t=json.loads((BASE/'trace-comparison.json').read_text())['arms'][arm]['known_kernel_ms']
    ax.barh([i+(j-.5)*.35 for i in range(len(keys))],[t[k]['mean'] for k in keys],height=.32,color=colors[j],label=['Tuned public','AsyncEP / 2 sources'][j])
ax.set_yticks(range(len(keys)),labels);ax.invert_yaxis();ax.set_xlabel('Mean kernel duration sum per layer / GPU (ms)')
ax.set_title('Native GPU payload kernels\n8 active DP ranks × 4096 tokens')
ax.legend(frameon=False);ax.grid(axis='x',alpha=.2)
fig.suptitle('H20 × 8 / DeepSeek V4 Flash FP8',fontsize=14)
fig.text(.5,-.14,'Right panel excludes CPU/event waits and protocol residency. Concurrent sums are not elapsed latency.\nA single diagnostic capture per arm; matched token shape does not verify identical expert routing.',ha='center',fontsize=9)
for suffix in ('svg','png'):fig.savefig(BASE/('public-source-waves.'+suffix),dpi=160,bbox_inches='tight')
