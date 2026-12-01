"""Learn class directions after accounting for variation between source recordings."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import batch_solution as csp
import fit


RESULTS = Path("recording_metric")
PINCH = int(np.flatnonzero(fit.CLASSES == "pinch")[0])
PROJECTION_WEIGHT = 0.30


def features(source, target):
    filters = csp.fit_csp_cov(source["C"], source["y"])
    left = fit.group_blocks(source, filters)
    right = fit.group_blocks(target, filters)
    width = sum(left[name].shape[1] for name in fit.BLOCKS)
    a, b = [], []
    for name, weight in zip(fit.BLOCKS, fit.WEIGHTS["spatial"]):
        scaler = StandardScaler().fit(left[name])
        scale = np.sqrt(weight * width / left[name].shape[1])
        a.append(scaler.transform(left[name]) * scale)
        b.append(scaler.transform(right[name]) * scale)
    return np.column_stack(a).astype("float64"), np.column_stack(b).astype("float64")


def class_projection(inputs, labels, recordings):
    groups = np.unique(recordings)
    n_classes = len(fit.CLASSES)
    means = np.empty((len(groups), n_classes, inputs.shape[1]))
    residual = np.empty_like(inputs)
    for i, group in enumerate(groups):
        for j in range(n_classes):
            selected = (recordings == group) & (labels == j)
            means[i, j] = inputs[selected].mean(axis=0)
            residual[selected] = inputs[selected] - means[i, j]
    centers = means.mean(axis=0)
    shifts = (means - centers).reshape(-1, inputs.shape[1])
    noise = 0.55 * (shifts.T @ shifts) / len(shifts)
    noise += 0.45 * (residual.T @ residual) / len(residual)
    noise.flat[::len(noise) + 1] += 0.45 * np.diag(noise).mean()
    contrasts = (centers - centers.mean(axis=0)).T
    return cho_solve(cho_factor(noise, overwrite_a=True, check_finite=False), contrasts,
                     check_finite=False)


def predict(source, target):
    x, t = features(source, target)
    projection = class_projection(x, source["y"], source["g"])
    scaled = StandardScaler().fit(x @ projection)
    zx, zt = scaled.transform(x @ projection), scaled.transform(t @ projection)
    source_raw, target_raw = fit.squared_dist(x, x), fit.squared_dist(t, x)
    source_projected, target_projected = fit.squared_dist(zx, zx), fit.squared_dist(zt, zx)

    def kernels():
        for gamma in (0.5, 1.0):
            source_kernel = ((1 - PROJECTION_WEIGHT) * np.exp(-gamma * source_raw) +
                             PROJECTION_WEIGHT * np.exp(-gamma * source_projected))
            target_kernel = ((1 - PROJECTION_WEIGHT) * np.exp(-gamma * target_raw) +
                             PROJECTION_WEIGHT * np.exp(-gamma * target_projected))
            yield source_kernel, target_kernel

    return fit.weighted_kernel_votes(kernels(), source["y"], source["g"], target["g"], beta=0.65)


def joint_targets(views, indices):
    output = {name: np.concatenate([view[name][indices] for view in views]) for name in views[0]}
    output["g"] = np.concatenate([view["g"][indices] + 100*k for k, view in enumerate(views)])
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[888, 5151])
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    source = fit.training_views(args.draws)
    views = [fit.load_view(seed) for seed in args.seeds]
    y, groups = views[0]["y"], views[0]["g"]
    for view in views[1:]:
        if not (np.array_equal(y, view["y"]) and np.array_equal(groups, view["g"]) and
                np.array_equal(views[0]["run"], view["run"])):
            raise ValueError("Validation crops differ in their recording segments")
    p = np.zeros((len(views), len(y), len(fit.CLASSES)))
    for fold, (_, ids) in enumerate(GroupKFold(7).split(y, groups=groups), 1):
        start = time.monotonic()
        held = np.unique(groups[ids])
        training = fit.take_rows(source, ~np.isin(source["g"], held))
        results = predict(training, joint_targets(views, ids))
        p[:, ids] = results.reshape(len(views), len(ids), len(fit.CLASSES))
        print(f"fold {fold} trained in {time.monotonic()-start:.1f}s", flush=True)
    rows = []
    for i, seed in enumerate(args.seeds):
        with np.load(f"validation_3draws_{seed}.npz") as incumbent:
            if not (np.array_equal(groups, incumbent["g"]) and np.array_equal(y, incumbent["y"])):
                raise ValueError(f"Different held-out recordings for crop {seed}")
            base = incumbent["all_signals"]
        choices = dict(all_signals=base, projected_kernel=p[i],
                       projected_blend_20=0.8*base + 0.2*p[i],
                       projected_blend_40=0.6*base + 0.4*p[i])
        for name, prob in choices.items():
            score = fit.metrics(y, prob, groups)
            pinch = f1_score(y == PINCH, prob.argmax(1) == PINCH)
            rows.append((seed, name, *score, pinch))
            print(f"{seed} {name}: overall {score[0]:.5f} pinch {pinch:.5f}", flush=True)
        np.savez_compressed(RESULTS / f"validation_{seed}.npz", **choices, y=y, g=groups)
    pd.DataFrame(rows, columns=["crop_seed", "model", "macro_f1", "file_mean", "file_q1", "pinch_f1"]
                 ).to_csv(RESULTS / "validation.csv", index=False)


if __name__ == "__main__":
    main()
