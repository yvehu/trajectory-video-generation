"""Build a provenance-labeled summary from completed follow-up runs."""

import csv
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


WORK = Path('work')
OUTPUT = Path('outputs')
SOURCES = Path(__file__).resolve().parent
SEEDS = (17, 67, 1071)


def rows(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def route_counts(path):
    result = {}
    for row in rows(path):
        k = int(row['waypoints'])
        key = (row['model'], k, row['placement'])
        total = int(row['clips'])
        result[key] = (round(float(row['route_success']) * total), total)
    return result


def ratio(values):
    return f'{values[0]}/{values[1]}'


def main():
    foreground = WORK / 'foreground-loss-followup'
    occlusion = WORK / 'occlusion-followup'
    diffusion = route_counts(foreground / 'summary.csv')
    hidden = rows(occlusion / 'occlusion-summary.csv')
    repeat = {seed: route_counts(WORK / f'regression-repeat-{seed}' / 'summary.csv') for seed in SEEDS}
    d = [
        (label, ratio(diffusion[model, 0, 'fork']), ratio(diffusion[model, 3, 'shared']), ratio(diffusion[model, 3, 'fork']))
        for model, label in [('diffusion_guided', 'Standard epsilon MSE'), ('diffusion_balanced', 'Foreground-balanced epsilon MSE')]
    ]
    o = [
        (label, f"{row['correct_reappearance']}/{row['clips']}", f"{row['false_presence_frames']}/{row['fully_hidden_frames']}")
        for row, label in zip(hidden, ('Clean training', 'Occlusion training'), strict=True)
    ]
    empirical = [
        (str(seed), ratio(values['regression', 0, 'fork']), ratio(values['regression', 3, 'shared']), ratio(values['regression', 3, 'fork']))
        for seed, values in repeat.items()
    ]
    table_specs = [
        ('Cold-start diffusion', ('Training loss', '0 points', 'Shared 3', 'Fork 3'), d),
        ('Occlusion recovery', ('Training data', 'Recovered', 'False visible'), o),
        ('Regression reproducibility', ('Training seed', '0 points', 'Shared 3', 'Fork 3'), empirical),
    ]
    descriptions = [
        'The two guided diffusion models used the same architecture, 480 training scenes, 3,600 updates, and 20 DDIM steps. They differ in how noisy-residual loss is weighted. The table counts correct requested routes across 24 fresh scenes, two requests per scene, and two sampling seeds.',
        'The two regressors used the same initialization, 480 underlying training scenes, and 1,800 updates. One was trained with a static occluder rendered into every clip. Both were scored on identical occluded clips from 24 fresh scenes. Recovery requires one detected object within 5 pixels at the first fully visible frame. False visible counts fully hidden frames that still contain a detected object.',
        'The three regression models used identical settings except model initialization and waypoint sampling seed. Each used 480 training scenes and 1,000 updates. Counts are for the same 24 new scenes with both requested routes. The zero-point and shared-point controls are paired by scene.',
    ]
    markdown = [
        '# Trajectory control reference experiment record', '',
        '**Provenance:** These results come from an assistant-implemented reference prototype. This record supports follow-up work and is separate from an independently authored course report.', '',
    ]
    tex = [
        r'\section*{AI-Assisted Prototype Reference}',
        r'\textbf{Working notes.} These measurements come from an assistant-implemented reference prototype. They are recorded separately from independently authored course results.',
    ]
    for (title, columns, data), description in zip(table_specs, descriptions, strict=True):
        markdown += [f'## {title}', '', description, '', '| ' + ' | '.join(columns) + ' |',
                     '| ' + ' | '.join(['---'] * len(columns)) + ' |']
        markdown += ['| ' + ' | '.join(row) + ' |' for row in data] + ['']
        if title == 'Cold-start diffusion':
            tex_data = [(label.replace('Foreground-balanced epsilon MSE', 'Balanced MSE')
                         .replace('Standard epsilon MSE', 'Standard MSE'), *values) for label, *values in data]
        else:
            tex_data = data
        tex += [r'\paragraph{' + title + '}', description, r'\par\smallskip',
                r'{\small\begin{tabular}{@{}l' + 'r'*(len(columns)-1) + '@{}}', r'\toprule',
                ' & '.join(columns) + r' \\', r'\midrule']
        tex += [' & '.join(row) + r' \\' for row in tex_data]
        tex += [r'\bottomrule', r'\end{tabular}}', r'\par\smallskip', '']

    markdown += ['## Reproduction files', '',
                 'The ZIP includes the training entry point, the route and occlusion scorers, run configurations, per-example scores, training logs and all new checkpoints. Run commands are saved in `commands.txt`.', '']
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / 'trajectory-new-reference-results.md').write_text('\n'.join(markdown), encoding='utf-8')
    (WORK / 'prototype_results.txt').write_text('\n'.join(tex), encoding='utf-8')
    shutil.copy2(WORK / 'prototype_results.txt', WORK / 'prototype_results.tex')
    commands = WORK / 'run_new_reference_commands.txt'
    if not commands.is_file():
        commands = SOURCES / 'commands.txt'
    collection = [('foreground', foreground), ('occlusion', occlusion)] + [(f'regression-seed-{seed}', WORK / f'regression-repeat-{seed}') for seed in SEEDS]
    with ZipFile(OUTPUT / 'trajectory-new-reference-experiments.zip', 'w', ZIP_DEFLATED) as archive:
        archive.write(commands, 'commands.txt')
        archive.write(OUTPUT / 'trajectory-new-reference-results.md', 'results.md')
        example = OUTPUT / 'trajectory-reference-occlusion-example.png'
        if example.is_file():
            archive.write(example, 'occlusion-example.png')
        for source in ('train_reference.py', 'score_reference.py', 'score_occlusion.py', 'report_reference_followup.py'):
            archive.write(SOURCES / source, source)
        archive.write(WORK / 'prototype_results.tex', 'prototype_results.tex')
        for title, folder in collection:
            for path in sorted(folder.iterdir()):
                if path.suffix in ('.csv', '.json', '.pt') and not path.name.endswith('-metadata.json'):
                    archive.write(path, f'runs/{title}/{path.name}')
    with ZipFile(OUTPUT / 'trajectory-new-reference-experiments.zip') as archive:
        assert archive.testzip() is None
    for title, columns, data in table_specs:
        print(title, *data, sep='\n')


if __name__ == '__main__':
    main()
