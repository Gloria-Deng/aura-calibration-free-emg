"""Smooth gesture probabilities using sensor distances within each recording."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

import batch_solution as batch
import fit
from final_grid import probability as existing_blend
from local_consensus import mutual_signal_average


SEEDS = (777, 888, 5151)
RAW = Path(os.environ.get("AURA_RAW_ROOT", "../nov23"))
HUM = Path(os.environ.get("AURA_HUM_ROOT", "../nov25"))
SETTINGS = (
    ("tight", 3, 0.30),
    ("medium", 5, 0.45),
    ("wide", 7, 0.55),
)


def load(path):
    with np.load(path) as saved:
        return dict(saved)


def sensor_distances(raw, hum):
    groups = raw["g"]
    raw_s = batch.ranknorm(raw["S"], groups)
    hum_s = batch.ranknorm(hum["S"], groups)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        distance = np.zeros((len(rows), len(rows)))
        for view, standalone in ((raw, raw_s), (hum, hum_s)):
            for block, weight in ((view["R"], 0.15), (view["M"], 0.15), (standalone, 0.20)):
                values = block[rows]
                distance += weight * cdist(values, values, "sqeuclidean") / values.shape[1]
        np.fill_diagonal(distance, np.inf)
        yield rows, distance


def diffuse(initial, distance, neighbors, share):
    if len(initial) < 3:
        return initial
    neighbors = min(neighbors, len(initial) - 1)
    nearest = np.argsort(distance, axis=1)[:, :neighbors]
    local_radius = np.take_along_axis(distance, nearest[:, -1:], axis=1).ravel()
    mutual_radius = np.sqrt(local_radius[:, None] * local_radius[None, :]).clip(min=1e-8)
    adjacency = np.zeros_like(distance, dtype=bool)
    adjacency[np.arange(len(distance))[:, None], nearest] = True
    weights = np.exp(-distance / mutual_radius) * (adjacency & adjacency.T)
    # Shared neighbors support an edge when some sensor channels disagree.
    shared = adjacency.astype(float) @ adjacency.T
    weights *= (1 + shared) / (neighbors + 1)
    weights[np.diag_indices_from(weights)] = 0.20
    transition = weights / weights.sum(axis=1, keepdims=True)
    output = initial
    for _ in range(3):
        output = (1 - share) * initial + share * (transition @ output)
    return output


def current_validation(seed, labels, groups):
    raw = load(RAW / "local_consensus" / f"validation_{seed}.npz")
    hum = load(HUM / "hum_experiment" / f"validation_{seed}.npz")
    for source in (raw, hum):
        if not (np.array_equal(source["y"], labels) and np.array_equal(source["g"], groups)):
            raise ValueError(f"Reference predictions differ in training action order for crop {seed}")
    return 0.50 * (raw["consensus_signal"] + hum["hum_conf50"])


def probability_pools(raw, hum):
    """Pool the two predictions using only their probabilities for the same action."""
    consensus = np.sqrt(raw * hum)
    consensus /= consensus.sum(axis=1, keepdims=True)
    raw_top = np.sort(raw, axis=1)[:, -2:]
    hum_top = np.sort(hum, axis=1)[:, -2:]
    raw_margin = raw_top[:, 1] - raw_top[:, 0]
    hum_margin = hum_top[:, 1] - hum_top[:, 0]
    hum_share = np.clip(0.50 + 0.50 * (hum_margin - raw_margin), 0.35, 0.65)[:, None]
    return {
        "geometric_pool": consensus,
        "margin_pool": (1 - hum_share) * raw + hum_share * hum,
    }


def candidates(raw, hum, raw_all, hum_base, full, consensus, hum_conf):
    initial = 0.50 * raw_all + 0.50 * hum_base
    current = 0.50 * (consensus + hum_conf)
    grids = {
        "grid25": existing_blend(full, consensus, hum_conf, 0.25, 0.50),
        "grid10": existing_blend(full, consensus, hum_conf, 0.10, 0.50),
        "grid00": current,
        **probability_pools(consensus, hum_conf),
    }
    smoothed = {name: initial.copy() for name, _, _ in SETTINGS}
    for rows, distance in sensor_distances(raw, hum):
        for name, neighbors, share in SETTINGS:
            smoothed[name][rows] = diffuse(initial[rows], distance, neighbors, share)
    for name, values in smoothed.items():
        grids[f"diffusion_{name}"] = values
        grids[f"diffusion_{name}_share25"] = 0.75 * current + 0.25 * values
        grids[f"diffusion_{name}_share50"] = 0.50 * current + 0.50 * values
    return grids


def validate(output):
    rows = []
    for seed in SEEDS:
        raw = load(RAW / "views" / f"{seed}.npz")
        hum = load(HUM / "views" / f"{seed}.npz")
        raw_all = load(RAW / f"validation_3draws_{seed}.npz")
        consensus = load(RAW / "local_consensus" / f"validation_{seed}.npz")
        hum_base = load(HUM / "hum_experiment" / f"validation_{seed}.npz")
        full = load(HUM / "hum_full_experiment" / f"validation_{seed}.npz")
        for view in (hum, raw_all, consensus, hum_base, full):
            if not all(np.array_equal(view[key], raw[key]) for key in ("y", "g")):
                raise ValueError(f"Recording and label alignment differs for crop {seed}")
        p = candidates(raw, hum, raw_all["all_signals"], hum_base["hum_base"],
                       full["all_hum50"], consensus["consensus_signal"], hum_base["hum_conf50"])
        for name, result in p.items():
            rows.append((seed, name, *fit.metrics(raw["y"], result, raw["g"])))
    frame = pd.DataFrame(rows, columns=["crop", "model", "macro_f1", "recording_mean", "recording_q1"])
    frame.to_csv(output / "validation.csv", index=False)
    summary = frame.groupby("model").agg(
        macro_mean=("macro_f1", "mean"), macro_min=("macro_f1", "min"),
        recording_mean=("recording_mean", "mean"), recording_q1=("recording_q1", "mean"),
    ).sort_values("macro_mean", ascending=False)
    summary.to_csv(output / "summary.csv")
    print(summary.round(5).to_string(), flush=True)


def predict(data, output):
    raw = load(RAW / "views" / "test.npz")
    hum = load(HUM / "views" / "test.npz")
    raw_all = load(RAW / "predictions" / "probabilities.npz")
    hum_base = load(HUM / "predictions" / "hum_probabilities.npz")
    full = load(HUM / "predictions" / "hum_full_probabilities.npz")
    ids = raw["ids"]
    if not (np.array_equal(ids, hum["ids"]) and np.array_equal(raw["g"], hum["g"])
            and all(np.array_equal(ids, view["action_id"]) for view in (raw_all, hum_base, full))):
        raise ValueError("Test action order differs among prediction files")
    consensus = mutual_signal_average(raw_all["all_signals"], raw, 0.30)
    p = candidates(raw, hum, raw_all["all_signals"], hum_base["hum_base"], full["all_hum50"],
                   consensus, hum_base["hum_conf50"])
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    np.savez_compressed(output / "probabilities.npz", **p, action_id=ids)
    for name, result in p.items():
        labels = pd.Series(fit.CLASSES[result.argmax(axis=1)], index=ids)
        submission = sample.assign(gesture=sample["action_id"].map(labels))
        if len(labels) != len(submission) or submission["gesture"].isna().any():
            raise ValueError("Expected one prediction for each competition action")
        submission.to_csv(output / f"aura_{name}.csv", index=False)
        differences = (result.argmax(axis=1) != p["grid00"].argmax(axis=1)).sum()
        print(f"{name}: {differences} differences from the current best", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("recording_diffusion"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    validate(args.output)
    predict(args.data, args.output)
