"""Reassess windows whose leading predictions are rest and pinch."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import fit
from pinch_pairwise import pair_probabilities, rivals
from recording_diffusion import HUM, RAW, SEEDS, load


REST = int(np.flatnonzero(fit.CLASSES == "rest")[0])
PINCH = int(np.flatnonzero(fit.CLASSES == "pinch")[0])
SHARE = 0.25


def cautious_windows(p):
    top = np.argsort(p, axis=1)[:, -2:]
    return (top == REST).any(axis=1) & (top == PINCH).any(axis=1)


def adjust(p, conditional, window):
    result = p.copy()
    mass = p[window, REST] + p[window, PINCH]
    result[window, PINCH] = (1 - SHARE) * p[window, PINCH] + SHARE * mass * conditional[window]
    result[window, REST] = mass - result[window, PINCH]
    return result


def variants(current, raw, conditional, device):
    window = cautious_windows(current)
    device_conditional = device[:, PINCH] / (device[:, PINCH] + device[:, REST])
    return {
        "grid00": current,
        "pairwise_pinch25": adjust(current, conditional, window & (rivals(raw) == REST)),
        "device_pinch25": adjust(current, device_conditional, window),
    }


def validate(raw_root, hum_root, output):
    rows = []
    for seed in SEEDS:
        raw = load(raw_root / "local_consensus" / f"validation_{seed}.npz")
        hum = load(hum_root / "hum_experiment" / f"validation_{seed}.npz")
        old = load(raw_root / f"validation_pinch_pairwise_{seed}.npz")
        device = load(hum_root / "device_dehum" / f"validation_{seed}.npz")
        y, groups = raw["y"], raw["g"]
        for reference in (hum, old, device):
            if not all(np.array_equal(reference[key], raw[key]) for key in ("y", "g")):
                raise ValueError(f"Recording or gesture alignment differs for crop {seed}")
        base = old["all_signals"]
        # The earlier experiment saved the mixture. Recover its binary estimate
        # by reversing the fixed mixture on rows where its opponent was rest.
        selected = rivals(base) == REST
        conditional = np.zeros(len(base))
        conditional[selected] = (
            old["pairwise_25"][selected, PINCH] - 0.75 * base[selected, PINCH]
        ) / (0.25 * (base[selected, REST] + base[selected, PINCH]))
        current = 0.50 * (raw["consensus_signal"] + hum["hum_conf50"])
        for name, probability in variants(current, base, conditional, device["device_hum50_additive"]).items():
            guess = probability.argmax(axis=1)
            rows.append((seed, name, *fit.metrics(y, probability, groups),
                         f1_score(y == PINCH, guess == PINCH),
                         f1_score(y == REST, guess == REST),
                         ((y == PINCH) & (guess == REST)).sum(),
                         ((y == REST) & (guess == PINCH)).sum()))
    frame = pd.DataFrame(rows, columns=[
        "crop", "model", "macro_f1", "recording_mean", "recording_q1",
        "pinch_f1", "rest_f1", "pinch_as_rest", "rest_as_pinch",
    ])
    frame.to_csv(output / "validation.csv", index=False)
    summary = frame.groupby("model").agg(
        macro_f1=("macro_f1", "mean"), min_macro_f1=("macro_f1", "min"),
        pinch_f1=("pinch_f1", "mean"), rest_f1=("rest_f1", "mean"),
        recording_q1=("recording_q1", "mean"),
        pinch_as_rest=("pinch_as_rest", "sum"), rest_as_pinch=("rest_as_pinch", "sum"),
    ).sort_values("macro_f1", ascending=False)
    summary.to_csv(output / "summary.csv")
    print(summary.round(5).to_string(), flush=True)


def predict(data, raw_root, hum_root, output):
    current = load(hum_root / "predictions" / "grid_w00_h50_probabilities.npz")
    device = load(hum_root / "predictions" / "device_hum50_additive_probabilities.npz")
    raw = load(raw_root / "predictions" / "probabilities.npz")
    working_directory = Path.cwd()
    os.chdir(raw_root)
    try:
        target = fit.load_view("test")
        source = fit.training_views(6)
    finally:
        os.chdir(working_directory)
    ids = current["action_id"]
    if not all(np.array_equal(ids, reference) for reference in (
            raw["action_id"], device["action_id"], target["ids"])):
        raise ValueError("Different test action ordering across models")
    conditional = pair_probabilities(source, target, np.full(len(ids), REST))
    predictions = variants(current["p"], raw["all_signals"], conditional, device["p"])
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    for name, p in predictions.items():
        labels = pd.Series(fit.CLASSES[p.argmax(axis=1)], index=ids)
        csv = sample.assign(gesture=sample["action_id"].map(labels))
        if len(labels) != len(csv) or csv["gesture"].isna().any():
            raise ValueError("Expected one gesture for every competition action")
        csv.to_csv(output / f"aura_{name}.csv", index=False)
        changes = (p.argmax(axis=1) != current["p"].argmax(axis=1)).sum()
        print(f"{name}: {changes} different actions", flush=True)
    np.savez_compressed(output / "probabilities.npz", action_id=ids, **predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("pinch_focus"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    validate(RAW.resolve(), HUM.resolve(), args.output)
    predict(args.data, RAW.resolve(), HUM.resolve(), args.output)
