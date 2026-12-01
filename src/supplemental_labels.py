"""Test the additional labels already supplied in the v2 training spreadsheets."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

import aura_io
import batch_solution as csp
import fit
from prepare import DRAWS, build_features, save_view
from source_weighting import validate


RESULTS = Path("supplemental_labels")
DURATION = 1.4


def supplemental_windows():
    emg, imu, labels, groups = [], [], [], []
    for path in sorted(Path("sensor_cache").glob("train_*.parquet")):
        group = int(path.stem.split("_")[1])
        data = pd.read_parquet(path)
        boundary = (data["label"].ne(data["label"].shift()) |
                    data["label_source"].ne(data["label_source"].shift()))
        for _, block in data.groupby(boundary.cumsum(), sort=False):
            label = block["label"].iloc[0]
            if block["label_source"].iloc[0] != "optical" or label not in aura_io.CLASSES:
                continue
            t = block["t"]
            if t.iloc[-1] - t.iloc[0] < 1.38:
                continue
            midpoint = 0.5 * (t.iloc[-1] + t.iloc[0])
            selected = block.loc[t.between(midpoint-DURATION/2, midpoint+DURATION/2)]
            if len(selected) < 40:
                continue
            emg.append(aura_io.centre(aura_io.emg_from_block(selected)))
            imu.append(aura_io.centre(aura_io.imu_from_block(selected)))
            labels.append(aura_io.CLASSES.index(label))
            groups.append(group)
    return np.stack(emg), np.stack(imu), np.asarray(labels), np.asarray(groups)


def training_views(draws):
    paths = [RESULTS / f"source_{seed}.npz" for seed in DRAWS[:draws]]
    if not all(path.exists() for path in paths):
        start = time.monotonic()
        emg, imu, y, g = supplemental_windows()
        print(f"{len(y)} extra labeled actions from {len(np.unique(g))} recordings", flush=True)
        with np.load("training_windows.npz") as saved:
            guided = dict(saved)
        for seed, path in zip(DRAWS, paths):
            if path.exists():
                continue
            ix = csp.draw_indices(guided, seed)
            groups = np.r_[guided["subj"][ix], g]
            features = build_features(np.concatenate((guided["emg"][ix], emg)),
                                      np.concatenate((guided["imu"][ix], imu)), groups)
            extra = np.arange(len(groups)) >= len(ix)
            save_view(path, **features, y=np.r_[guided["y"][ix], y], g=groups, supplemental=extra)
            print(f"prepared crop {seed} in {time.monotonic()-start:.1f}s", flush=True)
    parts = []
    for path in paths:
        with np.load(path) as packet:
            parts.append(dict(packet))
    combined = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    combined["batch"] = np.concatenate([part["g"] + 100*i for i, part in enumerate(parts)])
    return combined


def predict(source, target):
    guided = ~source["supplemental"]
    filters = csp.fit_csp_cov(source["C"][guided], source["y"][guided])
    a, b = fit.group_blocks(source, filters), fit.group_blocks(target, filters)
    dist, cross = fit.distances(a, b, fit.WEIGHTS["spatial"])
    kernels = ((np.exp(-factor * dist), np.exp(-factor * cross)) for factor in (0.5, 1.0))
    trust = np.where(guided, 1.0, 0.30)
    return fit.weighted_kernel_votes(kernels, source["y"], source["g"], target["g"],
                                     beta=0.65, train_weights=trust)


def variants(base, extra):
    return dict(all_signals=base, supplemental_labels=extra,
                supplemental_blend_20=0.80*base+0.20*extra,
                supplemental_blend_35=0.65*base+0.35*extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=3)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    validate(args.draws, predictor=predict, variants=variants, output=RESULTS,
             training=training_views(args.draws))
