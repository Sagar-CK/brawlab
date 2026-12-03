"""Measured three-width pilot plots. Source: immutable final logs and checkpoints."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import report_style as style

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'data.json'
D=json.loads(SOURCE.read_text())
COLORS={256:style.COLORS[0],384:style.COLORS[1],512:style.COLORS[2]}
LABEL_Y={256:.240,384:.225,512:.255}
for mode,name,label,limit,labelx in [('allocation_hours_at_validation','loss-vs-allocation','Allocated H100 hours',2.20,2.07),
                                    ('targets_seen','loss-vs-exposure','Tick presentations (billions)',1.34,1.25)]:
    fig,ax=plt.subplots(figsize=(4.6,3.65),layout='constrained')
    style.base(ax, 'Learning for a time budget' if mode=='allocation_hours_at_validation' else 'Learning per example')
    for c in D['curves']:
        w=c['width'];h=c['history'];xs=[p[mode]/(1e9 if mode=='targets_seen' else 1) for p in h];ys=[p['loss'] for p in h]
        ax.plot(xs,ys,lw=1.8,color=COLORS[w]);ax.scatter(xs[-1],ys[-1],s=20,color=COLORS[w],zorder=3)
        ax.annotate(str(w),(xs[-1],ys[-1]),xytext=(labelx,LABEL_Y[w]),ha='left',va='center',color=COLORS[w],
                    arrowprops={'arrowstyle':'-','lw':.8,'color':COLORS[w]},fontsize=11)
    ax.set(xlim=(0,limit),ylim=(.215,.34),xlabel=label,ylabel='Next-action loss (nats)')
    ax.set_yticks([.22,.24,.26,.28,.30,.32,.34]);ax.grid(axis='y',color=style.GRID);ax.set_axisbelow(True)
    ax.set_xticks([0,.5,1,1.5,2] if mode=='allocation_hours_at_validation' else [0,.4,.8,1.2])
    for ext in ['png','svg','pdf']:style.save_figure(fig, ROOT/(name+'.'+ext),dpi=220,bbox_inches='tight',facecolor='white')
    plt.close(fig)
