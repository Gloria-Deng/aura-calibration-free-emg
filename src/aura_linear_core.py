"""Minimal classifier probe using only NumPy, SciPy and scikit-learn.

It reproduces the current recording-held-out incumbent from saved probability
matrices, then changes only the independent-window classifier boundary.
"""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEEDS = (777, 888, 5151)
CLASSES = np.array(["rest", "fist", "open", "point", "pinch", "thumb-up"])
REST, PINCH = 0, 4


def load(path):
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def metrics(labels, probability, groups):
    guess = probability.argmax(axis=1)
    per_group = [f1_score(labels[groups == group], guess[groups == group], average="macro",
                          labels=np.arange(6), zero_division=0)
                 for group in np.unique(groups)]
    return (f1_score(labels, guess, average="macro", labels=np.arange(6), zero_division=0),
            float(np.mean(per_group)), float(np.quantile(per_group, 0.25)),
            f1_score(labels == PINCH, guess == PINCH, zero_division=0))


def current_validation(root, seed, labels, groups):
    raw = load(root / "nov23/local_consensus" / f"validation_{seed}.npz")
    hum = load(root / "nov25/hum_experiment" / f"validation_{seed}.npz")
    device = load(root / "nov25/device_dehum" / f"validation_{seed}.npz")
    median = load(root / "nov27/median_reference/hum_experiment" / f"validation_{seed}.npz")
    for source in (raw, hum, device, median):
        if not (np.array_equal(source["y"], labels) and np.array_equal(source["g"], groups)):
            raise ValueError(f"Reference actions differ for crop {seed}")
    equal = 0.50 * (raw["consensus_signal"] + hum["hum_conf50"])
    top = np.argsort(equal, axis=1)[:, -2:]
    window = (top == REST).any(axis=1) & (top == PINCH).any(axis=1)
    conditional = device["device_hum50_additive"][:, PINCH] / (
        device["device_hum50_additive"][:, PINCH] + device["device_hum50_additive"][:, REST])
    corrected = equal.copy()
    mass = equal[window, REST] + equal[window, PINCH]
    corrected[window, PINCH] = 0.75 * equal[window, PINCH] + 0.25 * mass * conditional[window]
    corrected[window, REST] = mass - corrected[window, PINCH]
    return 0.85 * corrected + 0.15 * median["hum_conf50"]


def classifiers():
    return {
        "lda": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        "logistic": LogisticRegression(C=0.03, max_iter=800, class_weight="balanced"),
        "svc": SVC(C=2.0, gamma="scale", class_weight="balanced", cache_size=1200,
                   decision_function_shape="ovr"),
    }


def predict(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)
    decision = model.decision_function(x)
    return {f"svc_t{int(t)}": softmax(t * decision, axis=1) for t in (1.0, 2.0, 4.0)}


def model_name(model):
    return {"LinearDiscriminantAnalysis": "lda", "LogisticRegression": "logistic",
            "SVC": "svc"}[type(model).__name__]


def validate(root, output):
    output.mkdir(parents=True, exist_ok=True)
    train_views = [load(root / "nov23/views" / f"{seed}.npz") for seed in (100, 101, 102)]
    source = {key: np.concatenate([view[key] for view in train_views]) for key in ("S", "y", "g")}
    views = [load(root / "nov23/views" / f"{seed}.npz") for seed in SEEDS]
    labels, groups = views[0]["y"], views[0]["g"]
    for view in views[1:]:
        if not all(np.array_equal(view[key], views[0][key]) for key in ("y", "g", "run")):
            raise ValueError("Validation crops do not contain the same ordered actions")
    names = ("lda", "logistic", "svc_t1", "svc_t2", "svc_t4")
    result = {name: np.empty((len(SEEDS), len(labels), 6), dtype=np.float32) for name in names}
    for fold, (_, held) in enumerate(GroupKFold(7).split(labels, groups=groups), 1):
        began = time.monotonic()
        keep = ~np.isin(source["g"], groups[held])
        scaler = StandardScaler().fit(source["S"][keep])
        x = np.clip(scaler.transform(source["S"][keep]), -6, 6)
        targets = [np.clip(scaler.transform(view["S"][held]), -6, 6) for view in views]
        for model in classifiers().values():
            model.fit(x, source["y"][keep])
            base = model_name(model)
            for crop, target in enumerate(targets):
                pred = predict(model, target)
                if not isinstance(pred, dict):
                    pred = {base: pred}
                for key, value in pred.items():
                    result[key][crop, held] = value
        print(f"fold {fold}/7 completed in {time.monotonic() - began:.1f}s", flush=True)

    rows = []
    for crop, seed in enumerate(SEEDS):
        incumbent = current_validation(root, seed, labels, groups)
        values = {"incumbent": incumbent, **{name: result[name][crop] for name in names}}
        for name in names:
            for weight in (0.10, 0.20, 0.30):
                values[f"{name}_blend{int(weight * 100)}"] = (
                    (1 - weight) * incumbent + weight * result[name][crop])
        for name, probability in values.items():
            rows.append((seed, name, *metrics(labels, probability, groups)))
        np.savez_compressed(output / f"validation_{seed}.npz", **values, y=labels, g=groups)
    with (output / "validation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["crop", "model", "macro_f1", "recording_mean", "recording_q1", "pinch_f1"])
        writer.writerows(rows)
    aggregated = {}
    for row in rows:
        aggregated.setdefault(row[1], []).append(row)
    summary = []
    for name, items in aggregated.items():
        macro = np.array([item[2] for item in items])
        summary.append((name, float(macro.mean()), float(macro.min()),
                        float(np.mean([item[4] for item in items])),
                        float(np.mean([item[5] for item in items]))))
    summary.sort(key=lambda item: item[1], reverse=True)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "mean_macro", "min_macro", "recording_q1", "pinch_f1"])
        writer.writerows(summary)
    for row in summary:
        print("%-24s mean %.5f min %.5f q1 %.5f pinch %.5f" % row, flush=True)
    with (root / "nov27/electrode_shift/validation.csv").open(encoding="utf-8") as stream:
        expected = [row for row in csv.DictReader(stream)
                    if row["shift"] == "0" and row["model"] == "recording_median15"]
    actual = [row for row in rows if row[1] == "incumbent"]
    if not np.allclose([row[2] for row in actual], [float(row["macro_f1"]) for row in expected],
                       atol=1e-12, rtol=0):
        raise ValueError("Incumbent control did not reproduce the previous validation exactly")
    print("CONTROL_EXACT", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("linear_probe"))
    args = parser.parse_args()
    validate(args.root.resolve(), args.output.resolve())
