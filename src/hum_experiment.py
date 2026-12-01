"""Controlled raw/de-hummed covariance-kernel experiment for Aura.

All training, validation and inference are intended for the WHU hpxg partition.
The de-hum transform is window-local. Recording-neighbor variants are explicitly
named and are not independent-window live models.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import fit
from local_consensus import mutual_signal_average


RAW_ROOT = Path(os.environ.get("AURA_RAW_ROOT", "outputs/nov23"))
RESULTS = Path("hum_experiment")
PINCH = int(np.flatnonzero(fit.CLASSES == "pinch")[0])


def variants(probability, view, raw_base=None, raw_all=None, raw_view=None):
    """Return independently named raw, de-hummed and fixed-weight mixtures."""
    output = {"hum_base": probability}
    for amount in (0.30, 0.50):
        output[f"hum_conf{int(amount*100)}"] = fit.neighbor_average(probability, view, amount)
    output["hum_mutual30"] = mutual_signal_average(probability, view, 0.30)
    if raw_base is not None:
        output["raw_base"] = raw_base
        output["raw_conf50"] = fit.neighbor_average(raw_base, raw_view, 0.50)
        output["raw_mutual30"] = mutual_signal_average(raw_base, raw_view, 0.30)
        for hum_weight in (0.25, 0.50, 0.75):
            mixed = (1 - hum_weight) * raw_base + hum_weight * probability
            name = f"raw_hum{int(hum_weight*100)}"
            output[name] = mixed
            output[name + "_conf50"] = fit.neighbor_average(mixed, view, 0.50)
            output[name + "_mutual30"] = mutual_signal_average(mixed, view, 0.30)
    if raw_all is not None:
        for hum_weight in (0.25, 0.50, 0.75):
            mixed = (1 - hum_weight) * raw_all + hum_weight * probability
            name = f"incumbent_hum{int(hum_weight*100)}"
            output[name] = mixed
            output[name + "_conf50"] = fit.neighbor_average(mixed, view, 0.50)
            output[name + "_mutual30"] = mutual_signal_average(mixed, view, 0.30)
    return output


def load_raw_validation(seed):
    path = RAW_ROOT / f"validation_3draws_{seed}.npz"
    if not path.exists():
        return None
    with np.load(path) as saved:
        return saved["base_cov"], saved["all_signals"]


def validate(data, seeds, folds, draws):
    del data  # Validation uses the already prepared sensor-only views.
    RESULTS.mkdir(exist_ok=True)
    source = fit.training_views(draws)
    rows = []
    for seed in seeds:
        view = fit.load_view(seed)
        raw = load_raw_validation(seed)
        raw_view = None
        if raw is not None:
            with np.load(RAW_ROOT / "views" / f"{seed}.npz") as saved:
                raw_view = dict(saved)
            if not (np.array_equal(view["y"], raw_view["y"]) and
                    np.array_equal(view["g"], raw_view["g"])):
                raise ValueError(f"Raw and de-hummed views differ for crop {seed}")
        probability = np.zeros((len(view["y"]), len(fit.CLASSES)))
        for fold, (_, held_rows) in enumerate(
                GroupKFold(folds).split(view["y"], groups=view["g"]), 1):
            held = np.unique(view["g"][held_rows])
            train = fit.take_rows(source, ~np.isin(source["g"], held))
            target = fit.take_rows(view, held_rows)
            probability[held_rows] = fit.batch_kernel(train, target, "base_cov")
            print(f"crop {seed} fold {fold}/{folds}: held recordings {held.tolist()}", flush=True)
        raw_base, raw_all = raw if raw is not None else (None, None)
        predictions = variants(probability, view, raw_base, raw_all, raw_view)
        if raw is not None:
            baseline_path = RAW_ROOT / "local_consensus" / f"validation_{seed}.npz"
            if baseline_path.exists():
                with np.load(baseline_path) as baseline:
                    predictions["incumbent_consensus_signal"] = baseline["consensus_signal"]
        for name, prediction in predictions.items():
            macro, file_mean, lower = fit.metrics(view["y"], prediction, view["g"])
            pinch = f1_score(view["y"] == PINCH, prediction.argmax(axis=1) == PINCH)
            rows.append((seed, name, macro, file_mean, lower, pinch))
            print(f"{seed} {name}: macro={macro:.5f} mean={file_mean:.5f} "
                  f"q1={lower:.5f} pinch={pinch:.5f}", flush=True)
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
                                         file_mean=("file_mean", "mean"),
                                         file_q1=("file_q1", "mean"),
                                         pinch_mean=("pinch_f1", "mean"))
                   .sort_values("macro_mean", ascending=False))
        summary.to_csv(RESULTS / "summary.csv")
        print(summary.round(5).to_string(), flush=True)


def predict(data, draws, *, write_csv=True):
    source = fit.training_views(draws)
    target = fit.load_view("test")
    probability = fit.batch_kernel(source, target, "base_cov")
    with np.load(RAW_ROOT / "predictions" / "probabilities.npz") as saved:
        if not np.array_equal(saved["action_id"], target["ids"]):
            raise ValueError("Raw and de-hummed test action order differs")
        raw_base, raw_all = saved["base_cov"], saved["all_signals"]
    with np.load(RAW_ROOT / "views" / "test.npz") as saved:
        raw_view = dict(saved)
    predictions = variants(probability, target, raw_base, raw_all, raw_view)
    Path("predictions").mkdir(exist_ok=True)
    np.savez_compressed("predictions/hum_probabilities.npz", **predictions,
                        action_id=target["ids"])
    if not write_csv:
        return
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    for name, prediction in predictions.items():
        labels = pd.Series(fit.CLASSES[prediction.argmax(axis=1)], index=target["ids"])
        submission = sample.assign(gesture=sample["action_id"].map(labels))
        if len(labels) != len(submission) or submission["gesture"].isna().any():
            raise ValueError("Expected one prediction for every sample action")
        submission.to_csv(Path("predictions") / f"{name}.csv", index=False)
        print(f"{name}: {len(submission)} actions", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("validate", "predict"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[777])
    parser.add_argument("--folds", type=int, default=7)
    parser.add_argument("--draws", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "validate":
        validate(args.data, args.seeds, args.folds, args.draws)
    else:
        predict(args.data, args.draws)


if __name__ == "__main__":
    main()
