"""Compare spatial features with a Stein kernel on aligned EMG covariances."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import fit
from recording_metric import features
from source_weighting import PINCH, SEEDS, validate


RESULTS = Path("covariance_geometry")
GEOMETRY_WEIGHT = 0.30
FUSION_WEIGHT = 0.35


def landmark_rows(source):
    rng = np.random.default_rng(2026)
    anchors = []
    for group in np.unique(source["g"]):
        for label in range(len(fit.CLASSES)):
            rows = np.flatnonzero((source["g"] == group) & (source["y"] == label))
            shuffled = rng.permutation(rows)
            _, unique = np.unique(source["run"][shuffled], return_index=True)
            anchors.extend(shuffled[np.sort(unique)[:2]])
    return np.array(anchors)


def regularize(covariances):
    channels = covariances.shape[-1]
    power = np.trace(covariances, axis1=-2, axis2=-1)
    matrices = channels * covariances / power.clip(min=1e-12)[..., None, None]
    return 0.95 * matrices + 0.05 * np.eye(channels)


def stein_kernel(left, landmarks):
    log_right = np.linalg.slogdet(landmarks)[1]
    output = np.empty((len(left), len(landmarks)))
    for start in range(0, len(left), 64):
        windows = left[start:start + 64]
        log_left = np.linalg.slogdet(windows)[1]
        midpoints = (windows[:, None] + landmarks[None, :]) * 0.5
        divergence = np.linalg.slogdet(midpoints)[1] - 0.5 * (log_left[:, None] + log_right)
        output[start:start + len(windows)] = np.exp(-2 * divergence.clip(min=0))
    return output


def geometry_features(source, target):
    anchors = landmark_rows(source)
    source_cov = regularize(source["C"])
    target_cov = regularize(target["C"])
    source_bands, target_bands = [], []
    for band in range(source_cov.shape[1]):
        left, right = source_cov[:, band], target_cov[:, band]
        landmarks = left[anchors]
        train = stein_kernel(left, landmarks)
        test = stein_kernel(right, landmarks)
        values, axes = np.linalg.eigh(train[anchors])
        mapping = axes / np.sqrt(values.clip(min=0.002))
        source_bands.append(train @ mapping)
        target_bands.append(test @ mapping)
    source_map = np.column_stack(source_bands)
    target_map = np.column_stack(target_bands)
    source_map /= np.linalg.norm(source_map, axis=1)[:, None]
    target_map /= np.linalg.norm(target_map, axis=1)[:, None]
    return source_map, target_map


def predict(source, target):
    x, t = features(source, target)
    spatial_source, spatial_target = fit.squared_dist(x, x), fit.squared_dist(t, x)
    g, h = geometry_features(source, target)
    geo_source = GEOMETRY_WEIGHT * (g @ g.T)
    geo_target = GEOMETRY_WEIGHT * (h @ g.T)

    def kernels():
        for gamma in (0.5, 1.0):
            yield ((1 - GEOMETRY_WEIGHT) * np.exp(-gamma * spatial_source) + geo_source,
                   (1 - GEOMETRY_WEIGHT) * np.exp(-gamma * spatial_target) + geo_target)

    return fit.weighted_kernel_votes(kernels(), source["y"], source["g"], target["g"], beta=0.65)


def variants(base, geometry):
    return dict(all_signals=base, covariance_geometry=geometry)


def compare_fusion():
    rows = []
    for seed in SEEDS:
        with np.load(RESULTS / f"validation_{seed}.npz") as current, \
                np.load(f"candidate_fusion/validation_{seed}.npz") as previous:
            y, groups = current["y"], current["g"]
            if not (np.array_equal(y, previous["y"]) and np.array_equal(groups, previous["g"])):
                raise ValueError(f"Different held-out recordings for crop {seed}")
            geometry = current["covariance_geometry"]
            fusion = previous["two_model_fusion"]
        mixed = (1 - FUSION_WEIGHT) * fusion + FUSION_WEIGHT * geometry
        for name, score in (("two_model_fusion", fusion), ("covariance_geometry", geometry),
                            ("geometry_fusion", mixed)):
            metrics = fit.metrics(y, score, groups)
            pinch = f1_score(y == PINCH, score.argmax(axis=1) == PINCH)
            rows.append((seed, name, *metrics, pinch))
            print(f"{seed} {name}: overall {metrics[0]:.5f}, pinch {pinch:.5f}", flush=True)
    pd.DataFrame(rows, columns=["crop_seed", "model", "macro_f1", "file_mean", "file_q1", "pinch_f1"]
                 ).to_csv(RESULTS / "fusion_comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=3)
    args = parser.parse_args()
    validate(args.draws, predictor=predict, variants=variants, output=RESULTS)
    compare_fusion()
