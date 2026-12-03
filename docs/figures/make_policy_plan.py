"""Render the README's synthetic example figures in the report's shared style."""
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parent
source = ROOT.parent / 'report/generate_state_figures.py'
spec = importlib.util.spec_from_file_location('policy_examples', source)
examples = importlib.util.module_from_spec(spec)
spec.loader.exec_module(examples)
m = examples.m

fig = m.plt.figure(figsize=(12, 10.8))
slots = [
    ('history', examples.win_learning, [.075,.75,.38,.20]),
    ('history-score', examples.history_score, [.59,.75,.37,.20]),
    ('architecture', m.architecture, [.22,.42,.24,.20]),
    ('inputs', m.input_subsets, [.745,.42,.22,.20]),
    ('objective', examples.return_objective, [.075,.065,.38,.20]),
    ('ppo', examples.ppo, [.59,.065,.37,.20]),
]
for name, draw, rect in slots:
    ax = fig.add_axes(rect)
    draw(ax)
for ext in ('svg', 'png', 'pdf'):
    m.save_figure(fig, ROOT / f'policy-study-plan.{ext}', dpi=160)
m.plt.close(fig)
