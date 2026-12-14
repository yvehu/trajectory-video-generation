"""Recompute pilot metrics and GIF examples on a machine with no CUDA or PyTorch."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def components(mask):
    remaining = set(zip(*np.nonzero(mask)))
    result = []
    while remaining:
        origin = remaining.pop()
        queue = [origin]
        area, sum_y, sum_x = 0, 0, 0
        while queue:
            y, x = queue.pop()
            area, sum_y, sum_x = area + 1, sum_y + y, sum_x + x
            for point in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if point in remaining:
                    remaining.remove(point)
                    queue.append(point)
        if area >= 12:
            result.append((sum_x / area, sum_y / area, area))
    return sorted(result, key=lambda item: item[2], reverse=True)


def score(clip, row):
    found = [components(frame >= 155) for frame in clip]
    votes = []
    for objects in found:
        near_gate = [(x, y) for x, y, area in objects if abs(x - row['cx']) <= 5]
        if not near_gate:
            continue
        if len(objects) != 1:
            votes.append(0)
        else:
            _, y = near_gate[0]
            displacement = y - row['cy']
            votes.append(int(np.sign(displacement)) if abs(displacement) > row['half_height'] else 0)
    detected_route = votes[0] if len(votes) >= 2 and len(set(votes)) == 1 else 0
    used = [(x, y, objects[0]) for frame, x, y in row['points'] if len(objects := found[frame]) == 1]
    distance = [float(np.hypot(px - x, py - y)) for x, y, (px, py, area) in used]
    return {'predicted_route': detected_route, 'success': int(detected_route == row['route']),
            'missing_frame_fraction': sum(not objects for objects in found) / len(found),
            'duplicate_frame_fraction': sum(len(objects) > 1 for objects in found) / len(found),
            'waypoint_observed': len(used), 'waypoint_requested': len(row['points']),
            'waypoint_error_px': float(np.mean(distance)) if distance else None}


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def demo(clip_a, clip_b, target_a, target_b, name, scene, out):
    frames = []
    labels = ('Target: upper', 'Output: upper', 'Target: lower', 'Output: lower')
    for i in range(len(clip_a)):
        panel = Image.new('RGB', (552, 190), '#18222f')
        draw = ImageDraw.Draw(panel)
        draw.text((12, 9), f'{name} | held-out scene {scene} | frame {i+1:02d}', fill='white')
        for column, (clip, label) in enumerate(zip((target_a, clip_a, target_b, clip_b), labels)):
            position = 12 + column * 136
            panel.paste(Image.fromarray(clip[i]).resize((128, 128), Image.Resampling.NEAREST).convert('RGB'), (position, 34))
            draw.text((position, 167), label, fill='white')
        frames.append(panel)
    frames[0].save(out / f'{name}-paired.gif', save_all=True, append_images=frames[1:], duration=110, loop=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    args = p.parse_args()
    all_rows, oracle_rows = [], []
    for path in sorted(args.run.glob('*-metadata.json')):
        name = path.name.removesuffix('-metadata.json')
        labels = json.loads(path.read_text(encoding='utf-8'))
        with np.load(args.run / f'{name}-predictions.npz') as data:
            clips, targets = data['predictions'], data['targets']
        local = []
        for i, (clip, target, label) in enumerate(zip(clips, targets, labels)):
            measurements = score(clip, label)
            if label['count'] == 0:
                oracle_rows.append(score(target, label)['success'])
            row = {'model': name, 'index': i, **{key: label[key] for key in ('scene', 'seed', 'route', 'count', 'placement')}, **measurements}
            local.append(row)
        all_rows.extend(local)
        preferred_count = 0 if name == 'diffusion_unguided' else 3
        pairs = defaultdict(dict)
        for row in local:
            if row['count'] == preferred_count and row['placement'] == 'fork':
                pairs[(row['scene'], row['seed'])][row['route']] = row
        # Use the lowest-ID held-out pair consistently, including failures.
        first_key = min(pairs)
        first = pairs[first_key]
        a, b = first[-1]['index'], first[1]['index']
        demo(clips[a], clips[b], targets[a], targets[b], name, first_key[0], args.run)
    if not all_rows:
        raise SystemExit('No exported predictions found')
    grouped = defaultdict(list)
    for row in all_rows:
        grouped[row['model'], row['count'], row['placement']].append(row)
    summary = []
    for (model, count, placement), rows in sorted(grouped.items()):
        rate = lambda key: round(float(np.mean([row[key] for row in rows])), 4)
        pair_map = defaultdict(dict)
        for row in rows:
            pair_map[row['scene'], row['seed']][row['route']] = row['success']
        pair_wins = sum(pair.get(-1, 0) and pair.get(1, 0) for pair in pair_map.values())
        distances = [row['waypoint_error_px'] for row in rows if row['waypoint_error_px'] is not None]
        found = sum(row['waypoint_observed'] for row in rows)
        requested = sum(row['waypoint_requested'] for row in rows)
        summary.append({'model': model, 'waypoints': count, 'placement': placement, 'clips': len(rows),
                        'route_success': rate('success'), 'both_routes_correct': round(pair_wins / len(pair_map), 4),
                        'invalid_route': round(sum(row['predicted_route'] == 0 for row in rows) / len(rows), 4),
                        'upper': sum(row['predicted_route'] == -1 for row in rows), 'lower': sum(row['predicted_route'] == 1 for row in rows),
                        'mean_waypoint_error_px_when_detected': round(float(np.mean(distances)), 3) if distances else None,
                        'waypoint_detection_rate': round(found / requested, 4) if requested else None,
                        'missing_frame_fraction': rate('missing_frame_fraction'), 'duplicate_frame_fraction': rate('duplicate_frame_fraction')})
    write_csv(args.run / 'per-sample.csv', all_rows)
    write_csv(args.run / 'summary.csv', summary)
    oracle = {'oracle_route_success': sum(oracle_rows) / len(oracle_rows), 'oracle_scored_clips': len(oracle_rows)}
    (args.run / 'scorer-validation.json').write_text(json.dumps(oracle, indent=2), encoding='utf-8')
    print(json.dumps(oracle), flush=True)
    for row in summary:
        if row['waypoints'] in (0, 3) and row['placement'] == 'fork':
            print(row, flush=True)


if __name__ == '__main__':
    main()
