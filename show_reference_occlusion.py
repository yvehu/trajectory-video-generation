"""Visualize one scored occlusion pair without changing any metrics."""

import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


run = Path('work/occlusion-followup')
files = ('regression_clean', 'regression_occluded')
with (run / 'occlusion-per-clip.csv').open(newline='', encoding='utf-8') as file:
    rows = list(csv.DictReader(file))
clean = [row for row in rows if row['model'] == files[0]]
trained = [row for row in rows if row['model'] == files[1]]
pairs = list(zip(clean, trained, strict=True))
assert all((a['scene'], a['requested_route']) == (b['scene'], b['requested_route']) for a, b in pairs)
index = next((i for i, (a, b) in enumerate(pairs)
              if int(a['false_presence_while_hidden']) > int(b['false_presence_while_hidden'])), 0)
label = json.loads((run / f'{files[0]}-metadata.json').read_text(encoding='utf-8'))[index]
with np.load(run / f'{files[0]}-predictions.npz') as data:
    raw, truth = data['predictions'][index], data['targets'][index]
with np.load(run / f'{files[1]}-predictions.npz') as data:
    adapted = data['predictions'][index]

start_hidden = label['fully_hidden_frames'][0]
first_clear = label['first_clear_frame']
indices = (max(0, start_hidden - 3), start_hidden, max(start_hidden, first_clear - 1), first_clear)
canvas = Image.new('RGB', (1200, 773), '#f7f9fc')
draw = ImageDraw.Draw(canvas)
fonts = Path(os.environ['SystemRoot']) / 'Fonts'
heading = ImageFont.truetype(str(fonts / 'segoeuib.ttf'), 35)
body = ImageFont.truetype(str(fonts / 'segoeui.ttf'), 24)
small = ImageFont.truetype(str(fonts / 'segoeui.ttf'), 19)
draw.text((31, 24), 'Object reappearance after synthetic occlusion', fill='#132437', font=heading)
draw.text((33, 79), f"AI-assisted reference example · held-out scene {label['scene']} · one selected route", fill='#465a70', font=small)
columns = ('Before cover', 'Fully covered', 'Before clear', 'First clear frame')
series = [('Ground truth', truth), ('Clean training', raw), ('Occlusion training', adapted)]
for col, (title, frame) in enumerate(zip(columns, indices)):
    x = 275 + col * 222
    draw.text((x, 129), title, fill='#132437', font=body)
    draw.text((x, 162), f'Frame {frame + 1}', fill='#465a70', font=small)
    for row, (name, clip) in enumerate(series):
        y = 195 + row * 184
        if col == 0:
            draw.text((31, y + 65), name, fill='#132437', font=body)
        tile = Image.fromarray(clip[frame]).resize((164, 164), Image.Resampling.NEAREST).convert('RGB')
        canvas.paste(tile, (x, y))
canvas.save('outputs/trajectory-reference-occlusion-example.png')
