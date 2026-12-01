"""Learn signal similarity from labeled recordings and apply it to v2 input features."""

import argparse
from pathlib import Path
import time

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.special import softmax
from sklearn.model_selection import GroupKFold

import fit
import batch_solution as csp


AMOUNTS = {"spatial": 0.0, "affinity_soft": 0.25, "affinity_strong": 0.50}


def pair_distances(view, indices):
    shape = view["S"][indices]
    blocks = [view["H"][indices], view["R"][indices], view["M"][indices],
              shape[:, :-fit.IMU_FEATURES], shape[:, -fit.IMU_FEATURES:]]
    dimensions = [(block, block.shape[1]) for block in blocks]
    distances = []
    for block, width in dimensions:
        distances.extend((pdist(block, "cityblock") / width,
                          pdist(block, "sqeuclidean") / width,
                          pdist(block, "cosine")))
    return np.nan_to_num(np.column_stack(distances), nan=1.0).astype("float32")


def training_pairs(view):
    signals, classes, files = [], [], []
    for batch in np.unique(view["batch"]):
        ix = np.flatnonzero(view["batch"] == batch)
        first, second = np.triu_indices(len(ix), 1)
        labels = view["y"][ix]
        low = np.minimum(labels[first], labels[second])
        high = np.maximum(labels[first], labels[second])
        signals.append(pair_distances(view, ix))
        classes.append(low * len(fit.CLASSES) + high)
        files.append(np.full(len(first), view["g"][ix[0]]))
    return np.vstack(signals), np.concatenate(classes), np.concatenate(files)


def train_similarity(signals, classes):
    count = len(fit.CLASSES)
    same = classes // count == classes % count
    # Keep frequent rest/rest pairs from dominating the training objective.
    weights = np.bincount(classes)[classes] ** -0.5
    for label in (False, True):
        mask = same == label
        weights[mask] /= weights[mask].sum()
    weights *= len(weights) / weights.sum()
    classifier = LGBMClassifier(n_estimators=170, learning_rate=0.05, num_leaves=12,
                                max_depth=4, min_child_samples=100, reg_lambda=4.0,
                                colsample_bytree=0.8, n_jobs=8, random_state=42,
                                verbosity=-1)
    return classifier.fit(signals, same, sample_weight=weights).booster_


def affinity_matrix(model, view, indices):
    size = len(indices)
    if size < 3:
        return np.eye(size)
    similarity = squareform(model.predict(pair_distances(view, indices)))
    nearest = np.argsort(-similarity, axis=1)[:, :2]
    confidence = np.take_along_axis(similarity, nearest, axis=1)
    strength = np.clip(2 * confidence - 1, 0, 1)
    mixing = np.eye(size)
    mixing[np.arange(size), np.arange(size)] -= strength.sum(axis=1) / 2
    mixing[np.arange(size)[:, None], nearest] = strength / 2
    return mixing


def predict(source, target, similarity):
    filters = csp.fit_csp_cov(source["C"], source["y"])
    x = fit.group_blocks(source, filters)
    t = fit.group_blocks(target, filters)
    d_train, d_test = fit.distances(x, t, fit.WEIGHTS["spatial"])
    groups, inverse = np.unique(source["g"], return_inverse=True)
    membership = np.eye(len(groups))[inverse]
    membership /= membership.sum(axis=0)
    labels = np.eye(len(fit.CLASSES))[source["y"]]
    held = [np.flatnonzero(target["g"] == key) for key in np.unique(target["g"])]
    mixers = [affinity_matrix(similarity, target, ix) for ix in held]
    output = {name: np.zeros((len(target["g"]), len(fit.CLASSES))) for name in AMOUNTS}
    for gamma in (0.5, 1.0):
        kernel = np.exp(-gamma * d_train)
        test_kernel = np.exp(-gamma * d_test)
        source_self = np.sum(membership * (kernel @ membership), axis=0)
        for ix, mix in zip(held, mixers):
            cross = test_kernel[ix]
            weights = fit.reference_weights(source_self, cross, membership, inverse, 0.65)
            difference = mix @ cross - cross
            views = {name: cross + amount * difference for name, amount in AMOUNTS.items()}
            for ridge in (0.01, 0.03):
                coef = fit.solve_kernel(kernel, labels, ridge / weights)
                for name, view in views.items():
                    output[name][ix] += softmax(4 * (view @ coef), axis=1) / 4
    return output


def validate(source, signals, classes, pair_files, seeds):
    summary = []
    for seed in seeds:
        validation = fit.load_view(seed)
        predictions = {name: np.zeros((len(validation["y"]), len(fit.CLASSES)))
                       for name in AMOUNTS}
        for fold, (_, ix) in enumerate(GroupKFold(7).split(validation["y"], groups=validation["g"]), 1):
            began = time.monotonic()
            target = fit.take_rows(validation, ix)
            files = np.unique(target["g"])
            training = fit.take_rows(source, ~np.isin(source["g"], files))
            pairs = ~np.isin(pair_files, files)
            model = train_similarity(signals[pairs], classes[pairs])
            for name, values in predict(training, target, model).items():
                predictions[name][ix] = values
            print(f"crop {seed} fold {fold} completed in {time.monotonic() - began:.0f}s",
                  flush=True)
        for name, values in predictions.items():
            scores = fit.metrics(validation["y"], values, validation["g"])
            summary.append((seed, name, *scores))
            print(f"{seed} {name} F1={scores[0]:.5f} recording Q1={scores[2]:.5f}", flush=True)
        pd.DataFrame(summary, columns=["crop_seed", "model", "macro_f1", "file_mean", "file_q1"]
                     ).to_csv("validation_affinity.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validate", "predict"])
    parser.add_argument("data", type=Path)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[888, 5151])
    args = parser.parse_args()
    source = fit.training_views(args.draws)
    signals, classes, pair_files = training_pairs(source)
    if args.stage == "validate":
        validate(source, signals, classes, pair_files, args.seeds)
    else:
        target = fit.load_view("test")
        model = train_similarity(signals, classes)
        prediction = predict(source, target, model)
        sample = pd.read_csv(args.data / "sample_submission.csv", usecols=["action_id"])
        for name in ("affinity_soft", "affinity_strong"):
            labels = pd.Series(fit.CLASSES[prediction[name].argmax(axis=1)], index=target["ids"])
            result = sample.assign(gesture=sample["action_id"].map(labels))
            if len(labels) != len(result) or result["gesture"].isna().any():
                raise ValueError("Expected one prediction for each competition action")
            result.to_csv(Path("predictions") / f"{name}.csv", index=False)
            print(f"{name}: {len(result)} actions written", flush=True)


if __name__ == "__main__":
    main()
