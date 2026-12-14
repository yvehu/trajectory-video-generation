from pathlib import Path
import csv

import matplotlib.pyplot as plt

stage = Path(__file__).resolve().parent
curve_path = stage.parent / 'followup/results/p1-clean-ema/eval-vs-step.csv'
with curve_path.open(newline='') as stream:
    rows = [row for row in csv.DictReader(stream) if row['count'] == '3' and row['placement'] == 'fork']
fig, ax = plt.subplots(figsize=(3.25, 1.8), layout='constrained')
for key, label, marker in [('success', 'Gate', 'o'), ('strict', 'Strict', 's')]:
    ax.plot([int(row['step']) / 1000 for row in rows],
            [100 * float(row[key]) for row in rows], marker=marker, markersize=3, label=label)
ax.set(xlabel='Optimizer updates (thousands)', ylabel='Success (%)', ylim=(0, 105),
       xticks=[5, 10, 20, 30, 40, 50], yticks=[0, 25, 50, 75, 100])
ax.tick_params(labelsize=8)
ax.xaxis.label.set_size(8)
ax.yaxis.label.set_size(8)
ax.grid(axis='y', alpha=.25)
ax.legend(loc='lower right', fontsize=8, frameon=False)
fig.savefig(stage / 'ema-development.pdf')
plt.close(fig)
