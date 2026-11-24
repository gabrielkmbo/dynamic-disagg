"""Plot the frozen P/D direction and transport counterfactuals from pd-scores.csv."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader((HERE/'pd-scores.csv').open()))
links = ['zero','fabric100','tcp-v6e','tcp-a100','cloud-ssh']
labels = ['Zero','100 Gb/s','TPU TCP','GPU TCP','Cloud SSH']
colors = {'gpu':'#c26327','tpu':'#176d7d'}
fig,axes=plt.subplots(2,3,figsize=(12,6.4),sharex=True)
fig.subplots_adjust(left=.082,right=.984,bottom=.17,top=.78,hspace=.23,wspace=.16)
fig.text(.08,.948,'How much does the KV link change inference?',size=20,weight='bold')
fig.text(.08,.895,'Frozen Qwen3-8B stages replayed at Jan’s fixed arrival rates. Both bounds cover the same 90% of offered requests.',size=10)
for j,w in enumerate('ABC'):
    for pre in colors:
        selected=[next(r for r in rows if r['workload']==w and r['prefill']==pre and r['decode']!=pre and r['link']==link) for link in links]
        for i,metric in enumerate(('joint90_ttft_ms','joint90_tpot_ms')):
            ax=axes[i,j]
            ax.plot(range(len(links)),[float(r[metric]) for r in selected],color=colors[pre],marker='o',ms=5,
                    label='A100 prefill → TPU decode' if pre=='gpu' else 'TPU prefill → A100 decode')
            ax.set_yscale('log')
            ax.grid(axis='y',alpha=.2)
            ax.spines[['top','right']].set_visible(False)
    axes[0,j].set_title(f"{w}   ·   {float(selected[0]['offered_rps']):g} req/s",fontsize=12,loc='left')
    axes[0,j].set_ylim(25,5e6)
    axes[1,j].set_ylim(10,4e3)
    for i,threshold in enumerate((float(selected[0]['ttft_limit_ms']),26)):
        ax=axes[i,j]
        ax.axhline(threshold,ls='--',lw=1,color='#747c83')
        ax.tick_params(labelleft=j==0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v/1e6:g}M' if v>=1e6 else f'{v/1e3:g}k' if v>=1000 else f'{v:g}'))
    axes[1,j].set_xticks(range(len(links)),labels,rotation=27,ha='right',fontsize=9)
axes[0,0].set_ylabel('Joint-90 TTFT (ms)')
axes[1,0].set_ylabel('Joint-90 TPOT (ms)')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.886),ncol=2,frameon=False,fontsize=10)
fig.text(.08,.035,'Dashed lines show Jan’s limits. TCP uses each host’s measured loopback time. Cloud SSH uses a shared-link fit to the project’s private route.',size=9)
fig.savefig(HERE/'transport-comparison.png',dpi=150,facecolor='white')
