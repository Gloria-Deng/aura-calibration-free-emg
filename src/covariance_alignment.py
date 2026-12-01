"""Compare partial, label-free covariance alignment in a shared feature subspace."""

import argparse
from functools import partial
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.covariance import oas
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import fit
from recording_metric import features, joint_targets
from source_weighting import validate


SUBSPACE_WEIGHT = 0.30
RESULTS = Path("covariance_alignment")
PINCH = int(np.flatnonzero(fit.CLASSES == "pinch")[0])


def align_recordings(x, groups, automatic=False):
    """Regularize the correlation correction for short unlabeled recordings."""
    aligned = np.empty_like(x)
    for group in np.unique(groups):
        rows = groups == group
        windows = x[rows]
        centered = windows - windows.mean(axis=0)
        if automatic:
            covariance, _ = oas(centered, assume_centered=True)
        else:
            covariance = centered.T @ centered / len(windows)
            covariance *= 0.60
            covariance.flat[::len(covariance) + 1] += 0.40
        eigenvalues, axes = np.linalg.eigh(covariance)
        partial_whitening = (axes * eigenvalues.clip(min=0.15)**-0.30) @ axes.T
        aligned[rows] = (windows - 0.5 * windows.mean(axis=0)) @ partial_whitening
    return aligned


def predict(source, target, compare=False, automatic=False):
    x, t = features(source, target)
    pca = PCA(n_components=48, whiten=True, svd_solver="randomized", random_state=42)
    zx = align_recordings(pca.fit_transform(x), source["batch"], automatic)
    zt = align_recordings(pca.transform(t), target["g"], automatic)
    source_raw, target_raw = fit.squared_dist(x, x), fit.squared_dist(t, x)
    source_aligned, target_aligned = fit.squared_dist(zx, zx), fit.squared_dist(zt, zx)

    def kernels():
        for gamma in (0.5, 1.0):
            source_kernel = ((1 - SUBSPACE_WEIGHT) * np.exp(-gamma * source_raw) +
                             SUBSPACE_WEIGHT * np.exp(-gamma * source_aligned))
            target_kernel = ((1 - SUBSPACE_WEIGHT) * np.exp(-gamma * target_raw) +
                             SUBSPACE_WEIGHT * np.exp(-gamma * target_aligned))
            yield source_kernel, target_kernel

    aligned = fit.weighted_kernel_votes(kernels(), source["y"], source["g"], target["g"], beta=0.65)
    if not compare:
        return aligned
    original = ((np.exp(-gamma * source_raw), np.exp(-gamma * target_raw)) for gamma in (0.5, 1.0))
    unaligned = fit.weighted_kernel_votes(original, source["y"], source["g"], target["g"], beta=0.65)
    return unaligned, aligned


def variants(base, aligned):
    return dict(all_signals=base, covariance_alignment=aligned,
                aligned_blend_20=0.80*base + 0.20*aligned,
                aligned_blend_35=0.65*base + 0.35*aligned)


def validate_partition(draws):
    seeds = (888, 5151)
    source = fit.training_views(draws)
    views = [fit.load_view(seed) for seed in seeds]
    y, groups = views[0]["y"], views[0]["g"]
    if not all(np.array_equal(views[0][name], views[1][name]) for name in ("y", "g", "run")):
        raise ValueError("Crops refer to different training actions")
    names = ("spatial", "covariance_alignment")
    output = {name: np.empty((len(seeds), len(y), len(fit.CLASSES))) for name in names}
    splitter = GroupKFold(n_splits=7, shuffle=True, random_state=84)
    for fold, (_, ix) in enumerate(splitter.split(y, groups=groups), 1):
        began = time.monotonic()
        training = fit.take_rows(source, ~np.isin(source["g"], groups[ix]))
        target = joint_targets(views, ix)
        for name, predictions in zip(names, predict(training, target, compare=True)):
            output[name][:, ix] = predictions.reshape(len(seeds), len(ix), -1)
        print(f"alternate fold {fold} completed in {time.monotonic()-began:.1f}s", flush=True)
    rows = []
    for k, seed in enumerate(seeds):
        for name, values in output.items():
            p = values[k]
            scores = fit.metrics(y, p, groups)
            pinch = f1_score(y == PINCH, p.argmax(axis=1) == PINCH)
            rows.append((seed, name, *scores, pinch))
            print(f"{seed} {name}: overall {scores[0]:.5f} pinch {pinch:.5f}", flush=True)
        np.savez_compressed(RESULTS / f"partition_{seed}.npz",
                            **{name: values[k] for name, values in output.items()}, y=y, g=groups)
    pd.DataFrame(rows, columns=["crop_seed", "model", "macro_f1", "file_mean", "file_q1", "pinch_f1"]
                 ).to_csv(RESULTS / "partition.csv", index=False)


def write_submission(data, draws, automatic=False):
    test = fit.load_view("test")
    p = predict(fit.training_views(draws), test, automatic=automatic)
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    labels = pd.Series(fit.CLASSES[p.argmax(axis=1)], index=test["ids"])
    submission = sample.assign(gesture=sample["action_id"].map(labels))
    if len(labels) != len(submission) or submission["gesture"].isna().any():
        raise ValueError("Expected one prediction for each competition action")
    name = "covariance_adaptive" if automatic else "covariance_alignment"
    submission.to_csv(f"predictions/{name}.csv", index=False)
    np.savez_compressed(Path(name) / "test_probabilities.npz", p=p, action_id=test["ids"])
    print(f"{name}: {len(submission)} actions written", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--automatic-shrinkage", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predict-data", type=Path)
    mode.add_argument("--alternate-partition", action="store_true")
    args = parser.parse_args()
    directory = Path("covariance_adaptive") if args.automatic_shrinkage else RESULTS
    directory.mkdir(exist_ok=True)
    if args.predict_data:
        write_submission(args.predict_data, args.draws, args.automatic_shrinkage)
    elif args.alternate_partition:
        validate_partition(args.draws)
    else:
        predictor = partial(predict, automatic=args.automatic_shrinkage)
        validate(args.draws, predictor=predictor, variants=variants, output=directory)
