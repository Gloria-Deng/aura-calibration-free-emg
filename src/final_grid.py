"""Fine probability-grid search around the conservative Aura final blend."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import fit
from local_consensus import mutual_signal_average


RAW_ROOT = Path(os.environ.get("AURA_RAW_ROOT", "outputs/nov23"))
RESULTS = Path("final_grid")
SEEDS = (777, 888, 5151)
PINCH = int(np.flatnonzero(fit.CLASSES == "pinch")[0])


def name_for(weight, hum_share):
    return f"grid_w{int(round(weight*100)):02d}_h{int(round(hum_share*100)):02d}"


def probability(full, incumbent, hum, weight, hum_share):
    return weight * full + (1 - weight) * ((1 - hum_share) * incumbent + hum_share * hum)


def validate():
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for seed in SEEDS:
        with np.load(f"hum_full_experiment/validation_{seed}.npz") as saved:
            full, y, groups = saved["all_hum50"], saved["y"], saved["g"]
        with np.load(RAW_ROOT / "local_consensus" / f"validation_{seed}.npz") as saved:
            incumbent = saved["consensus_signal"]
        with np.load(f"hum_experiment/validation_{seed}.npz") as saved:
            hum = saved["hum_conf50"]
        for weight in (0.0, 0.10, 0.15, 0.20, 0.25, 0.30):
            for hum_share in (0.25, 0.50, 0.75, 1.0):
                p = probability(full, incumbent, hum, weight, hum_share)
                macro, file_mean, lower = fit.metrics(y, p, groups)
                pinch = f1_score(y == PINCH, p.argmax(axis=1) == PINCH)
                rows.append((seed, name_for(weight, hum_share), weight, hum_share,
                             macro, file_mean, lower, pinch))
        print(f"crop {seed}: grid complete", flush=True)
    frame = pd.DataFrame(rows, columns=["crop_seed", "model", "full_weight", "hum_share",
                                        "macro_f1", "file_mean", "file_q1", "pinch_f1"])
    frame.to_csv(RESULTS / "validation.csv", index=False)
    summary = (frame.groupby(["model", "full_weight", "hum_share"])
               .agg(macro_mean=("macro_f1", "mean"), macro_min=("macro_f1", "min"),
                    macro_std=("macro_f1", "std"), file_mean=("file_mean", "mean"),
                    file_q1=("file_q1", "mean"), pinch_mean=("pinch_f1", "mean"))
               .reset_index().sort_values("macro_mean", ascending=False))
    summary.to_csv(RESULTS / "summary.csv", index=False)
    print(summary.head(20).round(5).to_string(index=False), flush=True)


def predict(data, top):
    summary = pd.read_csv(RESULTS / "summary.csv").head(top)
    with np.load("predictions/hum_full_probabilities.npz") as saved:
        full, ids = saved["all_hum50"], saved["action_id"]
    with np.load("predictions/hum_probabilities.npz") as saved:
        hum = saved["hum_conf50"]
    raw_view = dict(np.load(RAW_ROOT / "views" / "test.npz"))
    with np.load(RAW_ROOT / "predictions" / "probabilities.npz") as saved:
        incumbent = mutual_signal_average(saved["all_signals"], raw_view, 0.30)
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    output = Path("predictions")
    for row in summary.itertuples():
        p = probability(full, incumbent, hum, row.full_weight, row.hum_share)
        labels = pd.Series(fit.CLASSES[p.argmax(axis=1)], index=ids)
        submission = sample.assign(gesture=sample["action_id"].map(labels))
        if len(labels) != len(submission) or submission["gesture"].isna().any():
            raise ValueError("Expected one prediction for every sample action")
        submission.to_csv(output / f"{row.model}.csv", index=False)
        np.savez_compressed(output / f"{row.model}_probabilities.npz", p=p, action_id=ids)
        print(f"{row.model}: {len(submission)} actions", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("validate", "predict"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    if args.stage == "validate":
        validate()
    else:
        predict(args.data, args.top)


if __name__ == "__main__":
    main()
