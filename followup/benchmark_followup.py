import argparse
import csv
import gc
import time
from pathlib import Path

import torch

from train_followup import DEFAULT, checks, construct, hardware, loss_for, schedule


def main():
    parser = argparse.ArgumentParser(description="Measure peak training memory and update time.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    device = hardware()
    if device.type != "cuda":
        raise SystemExit("The memory benchmark requires CUDA.")
    checks()
    rng = torch.Generator().manual_seed(36)
    optimizer_steps = args.steps
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("gpu", "batch", "steps_timed", "seconds_per_step", "peak_allocated_mib",
                         "peak_reserved_mib", "status"))
        for batch in (16, 32, 64):
            row = [torch.cuda.get_device_name(), batch, optimizer_steps]
            model = optimizer = clean = features = loss = None
            try:
                model = construct("film-large").to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
                clean = torch.zeros(batch, 1, 16, 64, 64, device=device)
                features = torch.zeros(batch, 3, 16, 64, 64, device=device)
                alpha = schedule(device)
                torch.cuda.reset_peak_memory_stats()
                for index in range(optimizer_steps + 3):
                    if index == 3:
                        torch.cuda.synchronize()
                        started = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_for(model, clean, features, DEFAULT, alpha, device, rng)
                    loss.backward()
                    optimizer.step()
                torch.cuda.synchronize()
                row.extend(((time.perf_counter() - started) / optimizer_steps,
                            torch.cuda.max_memory_allocated() / 2**20,
                            torch.cuda.max_memory_reserved() / 2**20, "ok"))
            except torch.cuda.OutOfMemoryError:
                row.extend(("", "", "", "out_of_memory"))
            finally:
                del model, optimizer, clean, features, loss
                gc.collect()
                torch.cuda.empty_cache()
            writer.writerow(row)
            file.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()

