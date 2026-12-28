"""Write small synthetic circular orbits in the format DAF expects.

This checks the training and inference pipeline. The orbits are ideal
two-body circles, so scores on them say nothing about real performance.
"""
import argparse
import math
import pickle
from pathlib import Path

import pandas as pd
import torch

MU_EARTH = 398600.4418                 # km^3 / s^2
STEPS_PER_FILE = 170_000               # one-minute states
SPLITS = {"train": 4, "val": 2, "test": 2}


def circular_orbit(radius_km, inclination, phase, steps=STEPS_PER_FILE):
    """Return a (steps, 6) tensor of x, y, z in km and vx, vy, vz in km/s."""
    t = torch.arange(steps, dtype=torch.float64) * 60
    rate = math.sqrt(MU_EARTH / radius_km ** 3)
    speed = radius_km * rate
    angle = rate * t + phase
    cos_i, sin_i = math.cos(inclination), math.sin(inclination)
    states = torch.stack([
        radius_km * torch.cos(angle),
        radius_km * torch.sin(angle) * cos_i,
        radius_km * torch.sin(angle) * sin_i,
        -speed * torch.sin(angle),
        speed * torch.cos(angle) * cos_i,
        speed * torch.cos(angle) * sin_i,
    ], dim=1)
    return states.float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/demo")
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)

    generator = torch.Generator().manual_seed(0)

    def write_split(name, count):
        series, paths = [], []
        for k in range(count):
            r, i, p = torch.rand(3, generator=generator).tolist()
            ts = circular_orbit(6900 + 100 * r, 0.8 + 0.3 * i, 2 * math.pi * p)
            path = out / f"{name}_{k}.pt"
            torch.save(ts, path)
            series.append(ts)
            paths.append(str(path))
        return series, paths

    for name, count in SPLITS.items():
        series, paths = write_split(name, count)
        pd.DataFrame({"file_path": paths}).to_csv(out / f"{name}.csv", index=False)
        if name == "train":
            train = torch.cat(series)
            with open(out / "stats.pkl", "wb") as f:
                pickle.dump({"means": train.mean(0).tolist(), "stds": train.std(0).tolist()}, f)

    # inference.py scores each file on its own and drops incomplete batches of
    # 512 windows, so this file has to be longer than the others.
    path = out / "ICEYE_0.pt"
    torch.save(circular_orbit(6950, 1.0, 0.0, steps=512 * 602 + 1), path)
    pd.DataFrame({"file_id": ["demo"], "file_path": [str(path)]}).to_csv(out / "ICEYE_pt.csv", index=False)
    print(f"Demo data written to {out}")


if __name__ == "__main__":
    main()
