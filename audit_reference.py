"""Audit frozen trajectory predictions on CPU without changing the pilot scorer."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from score_reference import components, write_csv


THRESHOLDS = (135, 155, 175)


def audit_clip(clip, row, threshold):
    tracked = [components(frame >= threshold) for frame in clip]
    gate = [[obj for obj in objects if abs(obj[0] - row['cx']) <= 5] for objects in tracked]
    votes = []
    duplicate_at_gate = False
    for objects, crossing in zip(tracked, gate):
        if not crossing:
            continue
        if len(objects) != 1:
            duplicate_at_gate = True
            votes.append(0)
        else:
            offset = crossing[0][1] - row['cy']
            votes.append(int(np.sign(offset)) if abs(offset) > row['half_height'] else 0)

    if len(votes) >= 2 and len(set(votes)) == 1 and votes[0]:
        route = votes[0]
        outcome = 'correct' if route == row['route'] else 'wrong_side'
    elif not votes:
        route, outcome = 0, 'never_detected_at_gate'
    elif duplicate_at_gate:
        route, outcome = 0, 'multiple_objects_at_gate'
    elif len(votes) < 2:
        route, outcome = 0, 'only_one_gate_frame'
    elif 0 in votes:
        route, outcome = 0, 'center_lane_at_gate'
    else:
        route, outcome = 0, 'inconsistent_sides'

    endpoints = [tracked[0], tracked[-1]]
    endpoint_correct = all(
        len(objects) == 1 and np.hypot(objects[0][0] - row['x'][frame], objects[0][1] - row['y'][frame]) <= 5
        for frame, objects in zip((0, -1), endpoints)
    )
    single_frames = sum(len(objects) == 1 for objects in tracked)
    return route, outcome, int(outcome == 'correct' and endpoint_correct and single_frames >= 12)


def summarize(details):
    groups = defaultdict(list)
    for row in details:
        key = (row['model'], row['count'], row['placement'], row['threshold'])
        groups[key].append(row)
    rng = np.random.default_rng(42)
    rows = []
    for (model, count, placement, threshold), group in sorted(groups.items()):
        scenes = defaultdict(list)
        counts = Counter(row['outcome'] for row in group)
        for row in group:
            scenes[row['scene']].append(row['outcome'] == 'correct')
        per_scene = np.array([np.mean(values) for values in scenes.values()])
        boot = rng.choice(per_scene, size=(10000, len(per_scene)), replace=True).mean(axis=1)
        lo, hi = np.quantile(boot, (.025, .975))
        rows.append(dict(model=model, waypoints=count, placement=placement, threshold=threshold,
                         scenes=len(scenes), clips=len(group), correct=counts['correct'],
                         strict_success=sum(row['strict_success'] for row in group),
                         route_success=counts['correct']/len(group), lower=lo, upper=hi,
                         **{key: counts[key] for key in ('wrong_side', 'never_detected_at_gate', 'multiple_objects_at_gate',
                                                       'only_one_gate_frame', 'center_lane_at_gate', 'inconsistent_sides')}))
    return rows


def plot(rows, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, (ax, bx) = plt.subplots(1, 2, figsize=(11.8, 4.9), gridspec_kw={'width_ratios': (1.05, 1.1)}, layout='constrained')
    subset = [row for row in rows if row['threshold'] == 155 and row['model'] == 'regression']
    for placement, title, color, line, marker in [('fork', 'At the route fork', '#156989', '-', 'o'),
                                                  ('shared', 'On the shared path', '#9b4f23', '--', 's')]:
        series = [next(row for row in subset if row['waypoints'] == 0)] + [row for row in subset if row['placement'] == placement and row['waypoints']]
        x = [row['waypoints'] for row in series]
        y = np.array([row['route_success'] for row in series])
        bounds = [np.maximum(y - [row['lower'] for row in series], 0), np.maximum([row['upper'] for row in series] - y, 0)]
        ax.errorbar(x, y, yerr=bounds, marker=marker, color=color, ls=line, lw=2, capsize=4, label=title)
        if placement == 'fork':
            for row in series[1:]:
                left = row['waypoints'] == 1
                ax.annotate(f"{row['correct']}/{row['clips']}", (row['waypoints'], row['route_success']),
                            xytext=(-9 if left else 10, 13), ha='right' if left else 'left',
                            textcoords='offset points', color=color, fontsize=9)
    ax.set(xlabel='Number of waypoint frames', ylabel='Requested-route success', xticks=range(4), ylim=(-.05, 1.07), xlim=(-.18, 3.4))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc='upper left', frameon=False)
    ax.set_title('A   Where the waypoint is placed', loc='left', fontweight='semibold')
    ax.grid(axis='y', alpha=.24)

    trials = [next(row for row in rows if row['threshold'] == 155 and row['placement'] == 'fork' and row['model'] == model and row['waypoints'] == k)
              for model, k in [('regression', 0), ('regression', 3), ('diffusion_unguided', 0), ('diffusion_guided', 3)]]
    labels = ['Regression · 0 points', 'Regression · 3 points', 'Diffusion · no guidance', 'Diffusion · 3 points']
    fill = [('correct', 'Correct', '#156989'), ('multiple_objects_at_gate', 'Multiple objects at gate', '#ce8042'),
            ('never_detected_at_gate', 'No object at gate', '#b6bdc9')]
    values_left = np.zeros(len(trials))
    for key, label, color in fill + [('other', 'Other gate or route failure', '#596779')]:
        values = np.array([(row[key] if key != 'other' else row['clips'] - sum(row[k] for k, _, _ in fill))/row['clips'] for row in trials])
        if values.any():
            bx.barh(labels, values, left=values_left, color=color, label=label, height=.52)
        values_left += values
    bx.xaxis.set_major_formatter(PercentFormatter(1))
    bx.set(xlim=(0, 1), xlabel='Share of clips classified by gate outcome')
    bx.invert_yaxis()
    bx.set_title('B   Why clips fail route scoring', loc='left', fontweight='semibold')
    bx.legend(loc='lower left', bbox_to_anchor=(0, -.24), ncols=2, fontsize=8, frameon=False)
    for panel in (ax, bx):
        panel.spines[['top', 'right']].set_visible(False)
    figure.suptitle('Trajectory-control pilot on 12 held-out scenes', fontsize=16, fontweight='semibold')
    figure.savefig(destination, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    published = {}
    with (args.run / 'per-sample.csv').open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            published[row['model'], int(row['index'])] = int(row['predicted_route'])
    details = []
    repeat_predictions = defaultdict(list)
    for path in sorted(args.run.glob('*-metadata.json')):
        model = path.name.removesuffix('-metadata.json')
        labels = json.loads(path.read_text(encoding='utf-8'))
        with np.load(args.run / f'{model}-predictions.npz') as data:
            clips = data['predictions']
            targets = data['targets']
        for index, (clip, label) in enumerate(zip(clips, labels, strict=True)):
            if model == 'regression':
                repeat_predictions[tuple(label[key] for key in ('scene', 'route', 'count', 'placement'))].append(clip.tobytes())
            for threshold in THRESHOLDS:
                route, outcome, strict = audit_clip(clip, label, threshold)
                if threshold == 155:
                    assert route == published[model, index], (model, index)
                if label['count'] == 0:
                    assert audit_clip(targets[index], label, threshold)[0] == label['route'], (model, index, threshold)
                details.append(dict(model=model, threshold=threshold, route=route, outcome=outcome, strict_success=strict,
                                    **{key: label[key] for key in ('scene', 'seed', 'count', 'placement')}))
    repeated = sum(len(set(group)) == 1 for group in repeat_predictions.values())
    rows = summarize(details)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'trajectory-cpu-audit.csv', rows)
    plot(rows, args.output / 'trajectory-cpu-audit.png')
    print(f'Reproduced {len(published)} route decisions; deterministic regression repeat groups: {repeated}/{len(repeat_predictions)}')
    for row in rows:
        if row['placement'] == 'fork' and row['waypoints'] in (0, 3):
            print(row)


if __name__ == '__main__':
    main()
