import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
base=Path('/home/o_qinjin/Async_MoE/.runtime-cache/h20/source-waves-20261004')
fig,axes=plt.subplots(2,1,figsize=(10,5.5),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[1,2.1]})
selection=[]
for ax,wave in zip(axes,(8,2)):
    r=json.loads((base/f'trace-wave{wave}/extended.json').read_text())
    row=next(x for x in r['rows'] if x['frame']==2 and x['gpu']==7 and x['layer']=='model.model.layers.21.mlp.experts')
    selection.append(row)
    origin=row['input_ready']
    for group in row['groups']:
        g=group['group']
        for k,color in [('w13','#2563eb'),('w2','#059669')]:
            left=(group[k+'_start']-origin)/1e6
            width=(group[k+'_end']-group[k+'_start'])/1e6
            ax.barh(g,width,left=left,height=.5,color=color)
        ax.plot((group['copy_end']-origin)/1e6,g,marker='|',color='#ea580c',ms=15,mew=2)
        ax.plot((group['first_return_start']-origin)/1e6,g,marker='>',color='#7c3aed',ms=6)
    ax.axvline((row['all_copy_end']-origin)/1e6,color='#ea580c',ls='--',lw=1)
    ax.axvline((row['reduce_end']-origin)/1e6,color='#333333',ls=':',lw=1)
    ax.set_yticks(range(8//wave),[f'Sources {g*wave}-{(g+1)*wave-1}' for g in range(8//wave)])
    ax.invert_yaxis();ax.set_title(f'{wave} sources/group',loc='left',fontsize=11)
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
axes[-1].set_xlabel('ms after local input quantization completes (independent captures)')
fig.suptitle('Actual source-wave execution: frame 2, layer 21, CUDA device 0',fontsize=13)
fig.legend(handles=[Patch(color='#2563eb',label='W13'),Patch(color='#059669',label='W2'),
    Line2D([],[],color='#ea580c',marker='|',linestyle='None',label='Group ingress ready'),
    Line2D([],[],color='#ea580c',ls='--',label='All ingress ready'),
    Line2D([],[],color='#7c3aed',marker='>',linestyle='None',label='First return starts'),
    Line2D([],[],color='#333333',ls=':',label='Source reduce ends')],loc='outside lower center',ncol=3,fontsize=9)
fig.savefig(base/'source-waves-timeline.svg')
fig.savefig(base/'source-waves-timeline.png',dpi=160)
(base/'timeline-selection.json').write_text(json.dumps(dict(selection_rule='Fixed full-chunk frame 2, middle layer 21, CUDA device 0; illustration only, not an average.',rows=selection),indent=2)+'\n')
