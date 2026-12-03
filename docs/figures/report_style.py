"""Shared report figure style and explicitly synthetic policy examples.

Adapted from the November 15 storyboard. No run data or evaluation banks are read.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator, NullFormatter

COLORS = ['#2563eb', '#c46c16', '#168477', '#9858be']
INK, MUTED, GRID = '#17212b', '#64748b', '#d9dfe7'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11.5,
    'axes.labelsize': 11.5, 'axes.titlesize': 12.5,
    'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'text.color': INK, 'axes.labelcolor': INK,
    'xtick.color': INK, 'ytick.color': INK,
    'axes.edgecolor': GRID, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.spines.left': False,
    'axes.spines.bottom': False, 'axes.axisbelow': True,
    'grid.color': GRID, 'grid.linewidth': .6,
    'svg.fonttype': 'path', 'pdf.fonttype': 42,
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    'lines.linewidth': 1.9,
})

X = np.linspace(0, 100, 41)
H = np.array([32, 64, 128, 256])
H_LABELS = ['32 ticks', '64 ticks', '128 ticks', '256 ticks']
H_SHORT = ['32', '64', '128', '256']
WIN = np.array([18., 24., 29., 27.])
SYNTHETIC = {'status': 'SYNTHETIC EXAMPLES, NOT MEASUREMENTS OR FORECASTS', 'panels': {}}

def base(ax, title, xlabel='', ylabel=''):
    ax.set_title(title, loc='left', pad=15)
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel(ylabel, labelpad=7)
    ax.grid(axis='y')
    ax.tick_params(length=0, pad=6)

def trace(ax, x, y, color, label, end_y=None, band=0., dash='-'):
    ax.plot(x, y, color=color, linestyle=dash)
    if band:
        width = band * (.5 + .5 * np.asarray(x) / max(x))
        ax.fill_between(x, y-width, y+width, color=color, alpha=.11, linewidth=0)
    end_y = y[-1] if end_y is None else end_y
    ax.annotate(label, xy=(x[-1], y[-1]), xytext=(6, 0),
                textcoords='offset points', color=INK, fontsize=10.5, va='center') if end_y == y[-1] else ax.annotate(
        label, xy=(x[-1], y[-1]), xytext=(x[-1]+5, end_y),
        color=INK, fontsize=10.5, va='center',
        arrowprops={'arrowstyle':'-', 'color':color, 'lw':.8})

def bars(ax, names, values, errs, title, ylim=(0,65), ylabel='Mean points (%)', colors=None):
    base(ax, title, ylabel=ylabel)
    pos = np.arange(len(names))
    if colors is None: colors = [COLORS[0]] * len(names)
    ax.bar(pos, values, width=.55, color=colors, alpha=.7, linewidth=0)
    ax.errorbar(pos, values, yerr=errs, fmt='none', ecolor=INK, elinewidth=1., capsize=3)
    ax.set_xticks(pos, names)
    ax.set_ylim(*ylim)

def forest(ax, labels, values, errs, title, limits=(-12,12)):
    base(ax, title, 'Score change\n(percentage points)')
    ax.grid(False)
    ax.axvline(0, color=MUTED, lw=1)
    ypos = np.arange(len(labels))[::-1]
    for y, v, err in zip(ypos, values, errs):
        ax.errorbar(v, y, xerr=err, fmt='o', color=COLORS[0],
                    markersize=5, capsize=3, elinewidth=1.2)
    ax.set_yticks(ypos, labels)
    ax.set_ylim(-.65, len(labels)-.35)
    ax.set_xlim(*limits)
    ax.set_xticks(np.arange(np.ceil(limits[0]/5)*5,limits[1]+.1,5))

def loss_history(ax):
    base(ax, 'Past history', 'Training compute (% of budget)', 'Next-action loss (nats)')
    ends = [.43,.34,.28,.24]
    for i, end in enumerate(ends):
        y=end+(6.93-end)*np.exp(-X/8.5)+.09*(1-X/100)*np.exp(-X/70)
        y[0]=6.93
        trace(ax,X,y,COLORS[i],H_LABELS[i], end_y=[.65,.42,.27,.175][i], band=.012)
    ax.set_yscale('log'); ax.set_yticks([.25,.5,1,2,4,8], ['0.25','0.5','1','2','4','8'])
    ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(.13,8.5); ax.set_xlim(0,145); ax.set_xticks([0,25,50,75,100])
    SYNTHETIC['panels']['history_loss']={'history_ticks':H.tolist(),'end_loss':ends}

def loss_future(ax):
    base(ax, 'Future-action heads', 'Training compute (% of budget)', 'Per-head loss (nats)')
    for j,end in enumerate([.28,.38,.49,.62]):
        y=end+(6.93-end)*np.exp(-X/(8.5+j*.65))
        trace(ax,X,y,COLORS[j],f't + {j+1}',band=.012)
    ax.set_yscale('log');ax.set_yticks([.25,.5,1,2,4,8],['0.25','0.5','1','2','4','8'])
    ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(.19,8.5);ax.set_xlim(0,140);ax.set_xticks([0,25,50,75,100])

def win_learning(ax):
    base(ax,'Autonomous play','Training compute (% of budget)','Mean points (%)')
    for i,end in enumerate(WIN):
        y=end*(1-np.exp(-X/(23+i*6)))/(1-np.exp(-100/(23+i*6)))
        y+=.7*np.sin(X/11+i)*np.sin(X*np.pi/100)
        trace(ax,X,y,COLORS[i],H_LABELS[i],end_y=[16,22,34,28][i],band=2.5)
    ax.set_xlim(0,145);ax.set_ylim(0,44);ax.set_xticks([0,25,50,75,100])

def history_score(ax):
    base(ax,'Equal-compute comparison','History (ticks)','Mean points (%)')
    ax.set_xscale('log',base=2)
    ax.errorbar(H,WIN,yerr=[4,4.5,5,5.5],fmt='-',color=COLORS[0],capsize=4)
    for i,(h,m) in enumerate(zip(H,WIN)):
        ax.scatter(h*np.array([.97,1,1.03]),m+np.array([-2,1,1]),color=COLORS[i],s=19,zorder=4)
    ax.set_xticks(H,H_SHORT);ax.set_xlim(25,310);ax.set_ylim(0,42)

LADDER = np.array([
    [99,80,65,43,30,16,8],
    [100,87,75,51,37,23,12],
    [100,91,81,59,43,29,15],
    [100,92,83,57,39,28,14],
    [100,97,94,88,66,59,50],
],dtype=float)

def matrix(ax, values, row_labels, col_labels, title, split_col=None, last_ref=False):
    base(ax,title)
    ax.grid(False)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            val=values[row,col]
            ax.add_patch(Rectangle((col-.46,row-.42),.92,.84,color=COLORS[0],
                         alpha=.045+.29*val/100,linewidth=0))
            ax.text(col,row,f'{val:.0f}',ha='center',va='center',fontsize=11.5)
    ax.set_xticks(np.arange(len(col_labels)),col_labels)
    ax.xaxis.tick_top();ax.tick_params(axis='x',pad=10)
    ax.set_yticks(np.arange(len(row_labels)),row_labels)
    ax.set_xlim(-.55,len(col_labels)-.45);ax.set_ylim(len(row_labels)-.4,-.6)
    if split_col is not None:ax.axvline(split_col-.5,color=GRID,lw=1)
    if last_ref:ax.axhline(len(row_labels)-1.5,color=GRID,lw=1)

def bot_ladder(ax):
    vals=np.column_stack([LADDER,LADDER[:,-3:].mean(axis=1)])
    matrix(ax,vals,['32 ticks','64 ticks','128 ticks','256 ticks','Chosen bot'],
           ['Dummy','Weak','Easy','Medium','Hard','Extreme','Chosen','Top 3'],
           'Mean points (%) against each opponent',7,True)
    assert np.allclose(vals[:4,-1],WIN)
    SYNTHETIC['panels']['bot_ladder']={'rows':H_LABELS+['Chosen bot'],'values':vals.tolist()}

def architecture(ax):
    forest(ax,['Entity attention\nvs pooling','Learned positions\nvs rotary','Autoregressive\nvs independent'],
           [3.,-1.,1.5],[4.,3.,3.5],'Architecture changes',(-8,10))

def input_subsets(ax):
    forest(ax,['No geometry','No world objects','No combat timers','No past buttons'],
           [-4.,-2.,-9.,-5.],[3.5,3.,4.,4.],'Input groups',(-16,4))

def history_rl(ax):
    base(ax,'Revisit history after RL','History (ticks)','Mean points (%)')
    ax.set_xscale('log',base=2)
    for vals,c,name in [([18,29],MUTED,'BC'),([35,42],COLORS[0],'PPO')]:
        ax.errorbar([32,128],vals,yerr=[4,5],color=c,fmt='o-',capsize=3,markersize=4)
        ax.annotate(name,(128,vals[-1]),xytext=(7,0),textcoords='offset points',va='center',fontsize=10.5)
    ax.set_xticks([32,128],['32','128']);ax.set_xlim(25,215);ax.set_ylim(5,60)


def position(ax, kind, wide=False):
    if wide:
        ax.figure.subplots_adjust(left=.17,right=.985,top=.75,bottom=.12)
    elif kind in {'architecture','input-subsets','world-policy'}:
        ax.figure.subplots_adjust(left=.43,right=.97,top=.82,bottom=.25)
    else:
        ax.figure.subplots_adjust(left=.19,right=.97,top=.82,bottom=.25)


def save_figure(fig, path, **kwargs):
    """Write a figure, normalizing whitespace in generated SVG source."""
    path = Path(path)
    fig.savefig(path, **kwargs)
    if path.suffix == '.svg':
        path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n')
