"""Evaluate a pinch-focused classifier on the same recording holdouts as the ensemble."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVC

import batch_solution as csp
import fit
from local_consensus import mutual_signal_average


PINCH = int(np.flatnonzero(fit.CLASSES == "pinch")[0])
MIX = {"pairwise_25": 0.25, "pairwise_50": 0.50}


def pair_probabilities(source, target, opponents):
    filters = csp.fit_csp_cov(source["C"], source["y"])
    src = fit.group_blocks(source, filters)
    dst = fit.group_blocks(target, filters)
    result = np.empty(len(opponents))
    for opponent in np.unique(opponents):
        active = opponents == opponent
        pair = (source["y"] == PINCH) | (source["y"] == opponent)
        x = {name: matrix[pair] for name, matrix in src.items()}
        t = {name: matrix[active] for name, matrix in dst.items()}
        train_dist, target_dist = fit.distances(x, t, fit.WEIGHTS["spatial"])
        clf = SVC(kernel="precomputed", C=2.5, probability=True, random_state=42)
        clf.fit(np.exp(-0.5 * train_dist), source["y"][pair])
        pinch_column = int(np.flatnonzero(clf.classes_ == PINCH)[0])
        result[active] = clf.predict_proba(np.exp(-0.5 * target_dist))[:, pinch_column]
    return result


def rivals(probability):
    other = probability.copy()
    other[:, PINCH] = -np.inf
    return other.argmax(axis=1)


def fuse(probability, opponents, pair, amount):
    rows = np.arange(len(probability))
    scores = probability.copy()
    margin = probability[rows, opponents] + probability[:, PINCH]
    pinch = (1 - amount) * probability[:, PINCH] + amount * margin * pair
    scores[:, PINCH] = pinch
    scores[rows, opponents] = margin - pinch
    return scores


def validate(seeds):
    source = fit.training_views(3)
    summary = []
    for seed in seeds:
        view = fit.load_view(seed)
        with np.load(f"validation_3draws_{seed}.npz") as incumbent:
            if not (np.array_equal(incumbent["y"], view["y"]) and
                    np.array_equal(incumbent["g"], view["g"])):
                raise ValueError(f"Different recordings in crop seed {seed}")
            base = incumbent["all_signals"]
        opponents = rivals(base)
        pair = np.empty(len(base))
        folds = GroupKFold(7).split(view["y"], groups=view["g"])
        for fold, (_, ix) in enumerate(folds, 1):
            held = np.unique(view["g"][ix])
            training = fit.take_rows(source, ~np.isin(source["g"], held))
            target = fit.take_rows(view, ix)
            pair[ix] = pair_probabilities(training, target, opponents[ix])
            print(f"crop {seed} fold {fold} completed", flush=True)
        versions = {"all_signals": base}
        versions.update({name: fuse(base, opponents, pair, amount)
                         for name, amount in MIX.items()})
        versions["pairwise_signal"] = mutual_signal_average(versions["pairwise_25"], view, 0.20)
        for name, probability in versions.items():
            prediction = probability.argmax(axis=1)
            macro, file_mean, lower = fit.metrics(view["y"], probability, view["g"])
            pinch = f1_score(view["y"] == PINCH, prediction == PINCH)
            summary.append((seed, name, macro, file_mean, lower, pinch))
            print(f"{seed} {name} macro={macro:.5f} pinch={pinch:.5f}", flush=True)
        results = pd.DataFrame(summary, columns=["crop_seed", "model", "macro_f1", "file_mean",
                                                "file_q1", "pinch_f1"])
        results.to_csv("validation_pinch_pairwise.csv", index=False)
        np.savez_compressed(f"validation_pinch_pairwise_{seed}.npz", **versions, y=view["y"], g=view["g"])


def predict(data, add_consensus=False):
    target = fit.load_view("test")
    with np.load("predictions/probabilities.npz") as saved:
        if not np.array_equal(saved["action_id"], target["ids"]):
            raise ValueError("Action order differs from the submitted ensemble")
        base = saved["all_signals"]
    opponents = rivals(base)
    pair = pair_probabilities(fit.training_views(6), target, opponents)
    score = fuse(base, opponents, pair, MIX["pairwise_25"])
    name = "pinch_pairwise"
    if add_consensus:
        score = mutual_signal_average(score, target, 0.20)
        name = "pinch_signal"
    labels = pd.Series(fit.CLASSES[score.argmax(axis=1)], index=target["ids"])
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    submission = sample.assign(gesture=sample["action_id"].map(labels))
    if len(labels) != len(submission) or submission["gesture"].isna().any():
        raise ValueError("Expected one prediction for each competition action")
    submission.to_csv(Path("predictions") / f"{name}.csv", index=False)
    np.savez_compressed(Path("predictions") / f"{name}_probabilities.npz",
                        p=score, action_id=target["ids"])
    changed = np.count_nonzero(score.argmax(axis=1) != base.argmax(axis=1))
    print(f"{name}: {len(submission)} actions, {changed} choices changed from all_signals", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("validate", "predict"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[777, 888, 5151])
    parser.add_argument("--consensus", action="store_true")
    args = parser.parse_args()
    if args.stage == "validate":
        validate(args.seeds)
    else:
        predict(args.data, args.consensus)
