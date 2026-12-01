"""Evaluate class-dependent training loss for the spatial covariance kernel."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import fit
from low_force import PINCH, REST, combine
from recording_metric import joint_targets


SEEDS = (777, 888, 5151)
RESULTS = Path("source_weighting")
EXPONENT = 0.35


def predict(source, target):
    y = source["y"]
    count = np.bincount(y, minlength=len(fit.CLASSES))
    quality = count[y].astype(float)**(-EXPONENT)
    return fit.batch_kernel(source, target, "spatial", train_weights=quality)


def candidates(base, weighted):
    return dict(all_signals=base, weighted_source=weighted,
                weighted_blend_20=0.80*base + 0.20*weighted,
                weighted_blend_35=0.65*base + 0.35*weighted)


def validate(draws, predictor=predict, variants=candidates, output=RESULTS, training=None):
    output.mkdir(exist_ok=True)
    source = fit.training_views(draws) if training is None else training
    views = [fit.load_view(seed) for seed in SEEDS]
    y, g = views[0]["y"], views[0]["g"]
    for view in views[1:]:
        if not (np.array_equal(view["g"], g) and np.array_equal(view["y"], y)
                and np.array_equal(view["run"], views[0]["run"])):
            raise ValueError("Different recording segments across crop seeds")
    p = np.empty((len(SEEDS), len(y), len(fit.CLASSES)))
    for fold, (_, ix) in enumerate(GroupKFold(7).split(y, groups=g), 1):
        start = time.monotonic()
        subset = fit.take_rows(source, ~np.isin(source["g"], g[ix]))
        p[:, ix] = predictor(subset, joint_targets(views, ix)).reshape(len(SEEDS), len(ix), -1)
        print(f"fold {fold} completed in {time.monotonic()-start:.1f}s", flush=True)
    rows = []
    for k, seed in enumerate(SEEDS):
        with np.load(f"validation_3draws_{seed}.npz") as cached:
            if not (np.array_equal(cached["g"], g) and np.array_equal(cached["y"], y)):
                raise ValueError(f"Different held-out recordings for crop {seed}")
            models = variants(cached["all_signals"], p[k])
        for name, prob in models.items():
            scores = fit.metrics(y, prob, g)
            pinch = f1_score(y == PINCH, prob.argmax(1) == PINCH)
            rows.append((seed, name, *scores, pinch))
            print(f"{seed} {name}: overall {scores[0]:.5f} pinch {pinch:.5f}", flush=True)
        np.savez_compressed(output / f"validation_{seed}.npz", **models, y=y, g=g)
    pd.DataFrame(rows, columns=["crop_seed", "model", "macro_f1", "file_mean", "file_q1", "pinch_f1"]
                 ).to_csv(output / "validation.csv", index=False)


def compare_pinch():
    rows = []
    for seed in SEEDS:
        weighted_path = RESULTS / f"validation_{seed}.npz"
        previous_path = f"validation_pinch_pairwise_{seed}.npz"
        with np.load(weighted_path) as weighted, np.load(previous_path) as previous:
            y, groups = weighted["y"], weighted["g"]
            if not (np.array_equal(y, previous["y"]) and np.array_equal(groups, previous["g"])):
                raise ValueError(f"Different held-out recordings for crop {seed}")
            probability = weighted["weighted_source"]
            base = previous["pairwise_signal"]
            pair = probability[:, PINCH] / (probability[:, PINCH] + probability[:, REST])
            models = dict(pairwise_signal=base, weighted_pinch_20=combine(base, pair, 0.20),
                          weighted_pinch_40=combine(base, pair, 0.40))
        for name, probability in models.items():
            score = fit.metrics(y, probability, groups)
            pinch = f1_score(y == PINCH, probability.argmax(1) == PINCH)
            rows.append((seed, name, *score, pinch))
            print(f"{seed} {name}: overall {score[0]:.5f} pinch {pinch:.5f}", flush=True)
    pd.DataFrame(rows, columns=["crop_seed", "model", "macro_f1", "file_mean", "file_q1", "pinch_f1"]
                 ).to_csv(RESULTS / "pinch_comparison.csv", index=False)


def write_pinch(data, draws):
    target = fit.load_view("test")
    with np.load("predictions/pinch_signal_probabilities.npz") as previous:
        if not np.array_equal(previous["action_id"], target["ids"]):
            raise ValueError("Different action IDs in the pinch candidate")
        base = previous["p"]
    probability = predict(fit.training_views(draws), target)
    pair = probability[:, PINCH] / (probability[:, PINCH] + probability[:, REST])
    score = combine(base, pair, 0.40)
    labels = pd.Series(fit.CLASSES[score.argmax(1)], index=target["ids"])
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    submission = sample.assign(gesture=sample["action_id"].map(labels))
    if len(labels) != len(submission) or submission["gesture"].isna().any():
        raise ValueError("Expected one prediction for each competition action")
    submission.to_csv("predictions/weighted_pinch.csv", index=False)
    np.savez_compressed("predictions/weighted_pinch_probabilities.npz",
                        p=score, action_id=target["ids"])
    print(f"weighted_pinch: {len(submission)} actions written", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-pinch", action="store_true")
    mode.add_argument("--predict-pinch", type=Path)
    args = parser.parse_args()
    if args.compare_pinch:
        compare_pinch()
    elif args.predict_pinch:
        write_pinch(args.predict_pinch, args.draws)
    else:
        validate(args.draws)
