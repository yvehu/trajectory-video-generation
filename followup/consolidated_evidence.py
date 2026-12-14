import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from followup.train_followup import construct, draw, sample_data, schedule, score_batch, tensor_batch, DEFAULT, hardware, checks

ROOT = Path("followup/results")
DIFF = ROOT / "p2-clean-holdout"
REG = ROOT / "holdout-regression-17"
OUT = Path("followup/consolidated")
OUT.mkdir(exist_ok=True)
checks()

def csv_rows(path):
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))

def byte_clip(video):
    return ((video[:, 0].cpu().numpy() + 1)*127.5).round().astype(np.uint8)

rows = csv_rows(DIFF / "predictions-050000.csv")
by_scene = defaultdict(dict)
for row in rows:
    by_scene[int(row["scene"])][int(row["count"]), row["placement"], int(row["route"]), int(row["draw"])] = row
gap = []
for scene, all_rows in sorted(by_scene.items()):
    d = [int(all_rows[3, "fork", route, noise]["success"])-int(all_rows[3, "shared", route, noise]["success"])
         for route in (-1, 1) for noise in range(2)]
    gap.append(np.mean(d))
values = np.asarray(gap)
rng = np.random.default_rng(20261214)
sample = rng.choice(values, size=(10000, len(values)), replace=True).mean(1)
interval = np.quantile(sample,[.025,.975])
print(f"Paired gate gap: {values.mean():.6f} [{interval[0]:.6f},{interval[1]:.6f}]")
np.savetxt(OUT / "diffusion-fork-minus-shared-by-scene.csv",
           np.c_[sorted(by_scene), values], delimiter=",", header="scene,gate_gap", comments="", fmt=["%d","%.6f"])
regression = {int(row["scene"]):row for row in csv_rows(REG / "predictions-010000.csv")
              if row["count"] == "0" and row["route"] == "-1"}
for scene, records in sorted(by_scene.items()):
    zero = {int(records[0,"fork",-1,draw_id]["predicted_route"]): draw_id for draw_id in range(2)}
    if set(zero) != {-1,1}:
        continue
    if not all(records[0,"fork",side,zero[side]]["strict_success"] == "1" and
               records[3,"fork",side,0]["strict_success"] == "1" for side in (-1,1)):
        continue
    if float(regression[scene]["duplicate_frame_fraction"]) <= .15:
        continue
    break
else:
    raise ValueError("No paired qualitative example matched the criteria")
print(f"Selected scene {scene}, zero draws {zero}")
data = [(0,-1,zero[-1]), (0,1,zero[1]), (3,-1,0), (3,1,0)]
device = hardware()
if device.type == "cuda":
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
else:
    torch.set_num_threads(4)
model = construct("original").to(device).eval()
checkpoint = torch.load(ROOT / "p1-clean-ema" / "checkpoint-050000.pt", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["ema"])
samples = [sample_data(scene, side, count, "fork") for count,side,_ in data]
_, condition = tensor_batch(samples, device)
noise = torch.stack([torch.randn((1,16,64,64),generator=torch.Generator().manual_seed(scene*100+draw_id)) 
                     for _,_,draw_id in data]).to(device)
clips = byte_clip(draw(model, condition, noise, DEFAULT | {"target":"clean","precision":"fp32"}, schedule(device), device, 50, 1))
for clip, (target, _, label), (count, side, draw_id) in zip(clips, samples, data):
    scored = score_batch(clip, label)
    expected = by_scene[scene][count,"fork",side,draw_id]
    assert scored["strict_success"] == int(expected["strict_success"]) == 1
reg = construct("original").to(device).eval()
reg.load_state_dict(torch.load(ROOT / "p0-regression-17" / "checkpoint-010000.pt", map_location="cpu", weights_only=True)["model"])
reg_target = sample_data(scene, -1, 0, "fork")
_, condition = tensor_batch([reg_target], device)
r = byte_clip(draw(reg, condition, noise[:1], DEFAULT | {"kind":"regression"}, schedule(device), device, 1, 1))[0]
assert score_batch(r, reg_target[2])["duplicate_frame_fraction"] > .15
np.savez_compressed(OUT / "paired_example.npz", scene=scene, clips=np.asarray([samples[0][0],samples[1][0],r,*clips]),
                    noise_ids=np.asarray([zero[-1],zero[1]]), gap=np.asarray([values.mean(),*interval]))

