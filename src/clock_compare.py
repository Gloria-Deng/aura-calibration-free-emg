"""Compare the original sampling and fixed-time resampling on identical windows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fit import CLASSES, metrics


MODEL = "covariance_fusion"
WEIGHT = 0.35


def evaluate():
    rows = []
    for seed in (888, 5151):
        physical_path = f"clock/views/{seed}.npz"
        with np.load(f"views/{seed}.npz") as old_view, np.load(physical_path) as new_view:
            if not np.array_equal(old_view["run"], new_view["run"]):
                raise ValueError(f"Different recording segments in crop seed {seed}")
        physical_path = f"clock/validation_clock_{seed}.npz"
        with np.load(f"validation_covariance_{seed}.npz") as original, np.load(physical_path) as clock:
            if not (np.array_equal(original["y"], clock["y"]) and
                    np.array_equal(original["g"], clock["g"])):
                raise ValueError(f"Different validation windows in crop seed {seed}")
            p = original[MODEL]
            q = clock[MODEL]
            for name, prediction in (("original", p), ("clock", q),
                                     ("clock_blend", (1 - WEIGHT) * p + WEIGHT * q)):
                score = metrics(original["y"], prediction, original["g"])
                rows.append((seed, name, *score))
    result = pd.DataFrame(rows, columns=["crop_seed", "model", "macro_f1", "file_mean", "file_q1"])
    result.to_csv("validation_clock_compare.csv", index=False)
    print(result.to_string(index=False))


def write_predictions(data):
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    physical_path = "clock/predictions/probabilities.npz"
    with np.load("predictions/probabilities.npz") as original, np.load(physical_path) as clock:
        order = pd.Index(clock["action_id"]).get_indexer(original["action_id"])
        if (order < 0).any():
            raise ValueError("Missing action in the fixed-time predictions")
        prediction = (1 - WEIGHT) * original[MODEL] + WEIGHT * clock[MODEL][order]
        labels = pd.Series(CLASSES[prediction.argmax(axis=1)], index=original["action_id"])
    result = sample.assign(gesture=sample["action_id"].map(labels))
    if len(labels) != len(result) or result["gesture"].isna().any():
        raise ValueError("Expected one prediction for each competition action")
    result.to_csv("predictions/clock_blend.csv", index=False)
    print(f"Combined predictions for {len(result)} actions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    evaluate()
    if not args.metrics_only:
        write_predictions(args.data)
