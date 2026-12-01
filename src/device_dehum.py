"""Compare raw and de-hummed independent-window device kernels on Aura.

Every prediction is computed from one window's standalone features. No recording
neighbor graph, class quota, action order, or session statistic enters inference.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import fit
from live_kernel import predict as kernel_predict


RAW_ROOT = Path(os.environ.get("AURA_RAW_ROOT", "outputs/nov23"))
RESULTS = Path("device_dehum")
PINCH = int(np.flatnonzero(fit.CLASSES == "pinch")[0])


def named(probability):
    joint, additive = probability
    return {"joint": joint, "additive": additive, "mix": 0.5 * (joint + additive)}


def variants(raw, hum):
    output = {f"raw_{name}": value for name, value in raw.items()}
    output.update({f"hum_{name}": value for name, value in hum.items()})
    for name in ("joint", "additive", "mix"):
        for weight in (0.25, 0.50, 0.75):
            output[f"device_hum{int(weight*100)}_{name}"] = (
                (1 - weight) * raw[name] + weight * hum[name])
    return output


def evaluate(seed, y, groups, predictions):
    rows = []
    for name, probability in predictions.items():
        macro, file_mean, lower = fit.metrics(y, probability, groups)
        pinch = f1_score(y == PINCH, probability.argmax(axis=1) == PINCH)
        rows.append((seed, name, macro, file_mean, lower, pinch))
        print(f"{seed} {name}: macro={macro:.5f} mean={file_mean:.5f} "
              f"q1={lower:.5f} pinch={pinch:.5f}", flush=True)
    return rows


def validate(seeds, folds, draws):
    RESULTS.mkdir(exist_ok=True)
    source = fit.training_views(draws)
    rows = []
    for seed in seeds:
        view = fit.load_view(seed)
        probability = np.empty((2, len(view["y"]), len(fit.CLASSES)))
        for fold, (_, held_rows) in enumerate(
                GroupKFold(folds).split(view["y"], groups=view["g"]), 1):
            held = np.unique(view["g"][held_rows])
            train = fit.take_rows(source, ~np.isin(source["g"], held))
            target = fit.take_rows(view, held_rows)
            probability[:, held_rows] = kernel_predict(train, target)
            print(f"crop {seed} fold {fold}/{folds}: held {held.tolist()}", flush=True)
        hum = named(probability)
        baseline_path = RAW_ROOT / "live_kernel" / f"validation_{seed}.npz"
        with np.load(baseline_path) as baseline:
            if not (np.array_equal(baseline["y"], view["y"]) and
                    np.array_equal(baseline["g"], view["g"])):
                raise ValueError(f"Raw/de-hum device labels differ for crop {seed}")
            raw = {"joint": baseline["device_imu"], "additive": baseline["device_additive"],
                   "mix": baseline["device_mix"]}
        predictions = variants(raw, hum)
        rows.extend(evaluate(seed, view["y"], view["g"], predictions))
        np.savez_compressed(RESULTS / f"validation_{seed}.npz", **predictions,
                            y=view["y"], g=view["g"])
        pd.DataFrame(rows, columns=["crop_seed", "model", "macro_f1", "file_mean",
                                    "file_q1", "pinch_f1"]).to_csv(RESULTS / "validation.csv",
                                                                   index=False)
    if rows:
        summary = (pd.DataFrame(rows, columns=["crop_seed", "model", "macro_f1", "file_mean",
                                               "file_q1", "pinch_f1"])
                   .groupby("model").agg(macro_mean=("macro_f1", "mean"),
                                         macro_min=("macro_f1", "min"),
                                         macro_std=("macro_f1", "std"),
                                         file_mean=("file_mean", "mean"),
                                         file_q1=("file_q1", "mean"),
                                         pinch_mean=("pinch_f1", "mean"))
                   .sort_values("macro_mean", ascending=False))
        summary.to_csv(RESULTS / "summary.csv")
        print(summary.round(5).to_string(), flush=True)


def predict(data, draws):
    source = fit.training_views(draws)
    target = fit.load_view("test")
    probability = kernel_predict(source, target)
    predictions = {f"hum_{name}": value for name, value in named(probability).items()}
    Path("predictions").mkdir(exist_ok=True)
    np.savez_compressed("predictions/hum_device_probabilities.npz", **predictions,
                        action_id=target["ids"])
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    for name, value in predictions.items():
        labels = pd.Series(fit.CLASSES[value.argmax(axis=1)], index=target["ids"])
        submission = sample.assign(gesture=sample["action_id"].map(labels))
        if len(labels) != len(submission) or submission["gesture"].isna().any():
            raise ValueError("Expected one prediction for every sample action")
        submission.to_csv(Path("predictions") / f"{name}.csv", index=False)
        print(f"{name}: {len(submission)} actions", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("validate", "predict"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[777, 888, 5151])
    parser.add_argument("--folds", type=int, default=7)
    parser.add_argument("--draws", type=int, default=3)
    args = parser.parse_args()
    if args.stage == "validate":
        validate(args.seeds, args.folds, args.draws)
    else:
        predict(args.data, args.draws)


if __name__ == "__main__":
    main()
