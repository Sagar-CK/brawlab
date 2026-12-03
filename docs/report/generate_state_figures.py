"""Render the current report's synthetic game-state figures. No run data is read.

Reuses the initial storyboard's plotting helpers, preserving its archived examples.
Run from the repository with matplotlib available.
"""
from pathlib import Path
import importlib.util
import numpy as np
import shutil

ROOT = Path(__file__).resolve().parent
source = ROOT.parent / 'figures/report_style.py'
spec = importlib.util.spec_from_file_location('storyboard_templates', source)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
OUT = ROOT / 'state-figures'
OUT.mkdir(exist_ok=True)

def history_loss(ax):
    m.loss_history(ax)
    ax.set_xlabel('Expert ticks processed (millions)',labelpad=8)

def future_loss(ax):
    m.loss_future(ax)
    ax.set_xlabel('Expert ticks processed (millions)',labelpad=8)

def win_learning(ax):
    m.win_learning(ax)
    ax.set_xlabel('Expert ticks processed (millions)',labelpad=8)

def history_score(ax):
    m.history_score(ax)
    ax.set_title('At a fixed compute limit',loc='left',pad=15)

def return_objective(ax):
    m.bars(ax,['Plain BC','Return-weighted'],[29,33],[4,5],
           'Same examples and exposure',ylim=(0,55))

def objective_cost(ax):
    m.base(ax,'Training cost','Training GPU-hours','Mean points (%)')
    for end_t,end_y,c,label,dy in [(3.4,29,m.MUTED,'Plain BC',25),
                                   (3.9,33,m.COLORS[0],'Weighted',37)]:
        x=np.linspace(0,end_t,30)
        y=end_y*(1-np.exp(-3*x/end_t))/(1-np.exp(-3))
        m.trace(ax,x,y,c,label,band=2.5)
    ax.set_xlim(0,6);ax.set_xticks([0,1,2,3,4]);ax.set_ylim(0,50)

def ppo(ax):
    m.base(ax,'PPO from SFT','New real-game steps (millions)','Mean points (%)')
    x=np.linspace(0,10,21)
    y=29+13*(1-np.exp(-x/4))/(1-np.exp(-2.5))+1.2*np.sin(x*1.5)*np.sin(np.pi*x/10)
    m.trace(ax,x,y,m.COLORS[0],'PPO',band=4)
    m.trace(ax,x,np.full_like(x,29),m.MUTED,'SFT start',dash='--')
    ax.set_xlim(0,16);ax.set_xticks([0,2,4,6,8,10]);ax.set_ylim(15,60)

PANELS = [
    ('history-loss',history_loss,False),('future-loss',future_loss,False),
    ('win-learning',win_learning,False),('history-score',history_score,False),
    ('bot-ladder',m.bot_ladder,True),('architecture',m.architecture,False),
    ('input-subsets',m.input_subsets,False),('return-objective',return_objective,False),
    ('objective-cost',objective_cost,False),('ppo',ppo,False),('history-rl',m.history_rl,False),
]

if __name__ == '__main__':
    for name,func,wide in PANELS:
        fig,ax=m.plt.subplots(figsize=(9 if wide else 4.6,3.5 if wide else 3.65))
        func(ax);m.position(ax,name,wide)
        for ext in ('pdf', 'svg', 'png'):
            m.save_figure(fig, OUT/f'example-{name}.{ext}', dpi=160)
        m.plt.close(fig)
    for name in ('allocation', 'exposure'):
        shutil.copyfile(ROOT.parent/f'figures/size-pilot-20261115/loss-vs-{name}.pdf', OUT/f'measured-loss-vs-{name}.pdf')
    print(f'Wrote {len(PANELS)} synthetic panels and copied two measured panels.')
