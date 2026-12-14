"""Evaluate clean-trained and occlusion-trained reference checkpoints on the same scenes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from score_reference import components, write_csv


def score(clip, row):
    hidden = row['fully_hidden_frames']
    if not hidden:
        raise ValueError('Expected a fully occluded frame')
    frame = row['first_clear_frame']
    predicted = components(clip[frame] >= 155)
    error = None
    if len(predicted) == 1:
        x, y, _ = predicted[0]
        error = float(np.hypot(x-row['x'][frame], y-row['y'][frame]))
    return dict(scene=row['scene'], requested_route=row['route'], seed=row['seed'],
                fully_hidden_frames=len(hidden), first_clear_frame=frame,
                correct_reappearance=int(error is not None and error <= 5),
                reappearance_error_px=error,
                false_presence_while_hidden=sum(bool(components(clip[i] >= 155)) for i in hidden))


def verify_and_score(run):
    rows, summaries = [], []
    reference_labels, reference_targets = None, None
    for model in ('regression_clean', 'regression_occluded'):
        labels = json.loads((run / f'{model}-metadata.json').read_text(encoding='utf-8'))
        with np.load(run / f'{model}-predictions.npz') as data:
            clips, targets = data['predictions'], data['targets']
        if reference_labels is None:
            reference_labels, reference_targets = labels, targets
        else:
            assert labels == reference_labels and np.array_equal(targets, reference_targets)
        local = []
        for clip, target, label in zip(clips, targets, labels, strict=True):
            truth = score(target, label)
            assert truth['correct_reappearance'] == 1 and truth['false_presence_while_hidden'] == 0
            local.append(dict(model=model, **score(clip, label)))
        rows.extend(local)
        recovered = sum(row['correct_reappearance'] for row in local)
        false = sum(row['false_presence_while_hidden'] for row in local)
        total = sum(row['fully_hidden_frames'] for row in local)
        summaries.append(dict(model=model, clips=len(local), correct_reappearance=recovered,
                              false_presence_frames=false, fully_hidden_frames=total))
    write_csv(run / 'occlusion-per-clip.csv', rows)
    write_csv(run / 'occlusion-summary.csv', summaries)
    for summary in summaries:
        print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    verify_and_score(parser.parse_args().run)
