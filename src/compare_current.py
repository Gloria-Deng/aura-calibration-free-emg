"""Evaluate a new model in a fixed blend with the submitted pinch-adjusted classifier."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import fit
from pinch_focus import PINCH, REST, adjust, cautious_windows
from recording_diffusion import HUM, SEEDS, current_validation, load


def pinch_corrected(equal, device):
    p_pinch = device[:, PINCH] / (device[:, PINCH] + device[:, REST])
    return adjust(equal, p_pinch, cautious_windows(equal))


def blends(equal, device, extra):
    current = pinch_corrected(equal, device)
    return {
        "current": current,
        "new15": 0.85 * current + 0.15 * extra,
        "new30": 0.70 * current + 0.30 * extra,
    }


def validate(model, key, output):
    rows = []
    for seed in SEEDS:
        validation = load(model / f"validation_{seed}.npz")
        labels, groups = validation["y"], validation["g"]
        equal = current_validation(seed, labels, groups)
        device = load(HUM / "device_dehum" / f"validation_{seed}.npz")
        if not (np.array_equal(device["y"], labels) and np.array_equal(device["g"], groups)):
            raise ValueError(f"Device reference has different actions for crop {seed}")
        results = blends(equal, device["device_hum50_additive"], validation[key])
        for name, p in results.items():
            rows.append((seed, name, *fit.metrics(labels, p, groups)))
    frame = pd.DataFrame(rows, columns=["crop", "model", "macro_f1", "recording_mean", "recording_q1"])
    frame.to_csv(output / "validation.csv", index=False)
    summary = frame.groupby("model").agg(
        mean_macro_f1=("macro_f1", "mean"), min_macro_f1=("macro_f1", "min"),
        recording_mean=("recording_mean", "mean"), recording_q1=("recording_q1", "mean"),
    ).sort_values("mean_macro_f1", ascending=False)
    summary.to_csv(output / "summary.csv")
    print(summary.round(5).to_string(), flush=True)


def predict(data, prediction_file, key, output):
    equal = load(HUM / "predictions" / "grid_w00_h50_probabilities.npz")
    device = load(HUM / "predictions" / "device_hum50_additive_probabilities.npz")
    extra = load(prediction_file)
    submitted = load(Path("pinch_focus/probabilities.npz"))
    ids = equal["action_id"]
    if any(not np.array_equal(ids, item["action_id"]) for item in (device, extra, submitted)):
        raise ValueError("Test prediction IDs differ")
    results = blends(equal["p"], device["p"], extra[key])
    reference = submitted["device_pinch25"]
    if not np.array_equal(results["current"], reference):
        raise ValueError("Reproduced current scores differ from the submitted candidate")
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    for name in ("new15", "new30"):
        p = results[name]
        labels = pd.Series(fit.CLASSES[p.argmax(axis=1)], index=ids)
        submission = sample.assign(gesture=sample["action_id"].map(labels))
        if len(labels) != len(submission) or submission["gesture"].isna().any():
            raise ValueError("Expected one prediction for every submission action")
        submission.to_csv(output / f"aura_{key}_{name}.csv", index=False)
        differences = (p.argmax(axis=1) != reference.argmax(axis=1)).sum()
        print(f"{name}: {differences} different actions", flush=True)
    np.savez_compressed(output / "probabilities.npz", action_id=ids, **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("key")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    validate(args.model, args.key, args.output)
    predict(args.data, args.model / "probabilities.npz", args.key, args.output)
