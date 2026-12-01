"""Train and compare the competition and single-window EMG classifiers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from aura_io import resample_rows
import batch_solution as base_sol
from prepare import DRAWS, VALIDATION, standalone_features


CLASSES = np.array(base_sol.CLASSES)
BLOCKS = ("H", "R", "M", "C", "S")
IMU_FEATURES = 28
DEVICE_METHODS = {"device": None, "device_imu": 0.25}
WEIGHTS = {
    "base_cov": None,
    "hybrid": (0.26, 0.20, 0.19, 0.10, 0.25),
    "spatial": (0.15, 0.23, 0.23, 0.16, 0.23),
    "local_cov": None,
}
WEIGHTS["normalized"] = WEIGHTS["hybrid"]
METHODS = (*WEIGHTS, "prototype", *DEVICE_METHODS, "boost")


def load_view(seed):
    with np.load(Path("views") / f"{seed}.npz") as data:
        return dict(data)


def take_rows(view, mask):
    return {name: values[mask] for name, values in view.items()}


def training_views(draws):
    views = [load_view(seed) for seed in DRAWS[:draws]]
    merged = {name: np.concatenate([view[name] for view in views]) for name in views[0]}
    merged["batch"] = np.concatenate([view["g"] + 100 * i for i, view in enumerate(views)])
    return merged


def squared_dist(x, y):
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    return np.maximum(np.sum(x*x, axis=1)[:, None] + np.sum(y*y, axis=1)[None, :]
                      - 2 * (x @ y.T), 0) / x.shape[1]


def group_blocks(view, filters):
    groups = view.get("batch", view["g"])
    csp = base_sol.csp_transform(view["C"], filters, groups)
    extra = base_sol.ranknorm(view["S"], groups)
    return dict(H=view["H"], R=view["R"], M=view["M"], C=csp, S=extra)


def distances(train, test, weights):
    if weights is None:
        names = ("H", "R", "C", "M")
        x = np.column_stack([train[name] for name in names])
        t = np.column_stack([test[name] for name in names])
        scaler = StandardScaler()
        x = scaler.fit_transform(x)
        t = scaler.transform(t)
        return squared_dist(x, x), squared_dist(t, x)

    d_train = d_test = None
    for name, weight in zip(BLOCKS, weights):
        scaler = StandardScaler()
        x = scaler.fit_transform(train[name])
        t = scaler.transform(test[name])
        a, b = squared_dist(x, x), squared_dist(t, x)
        a *= weight
        b *= weight
        if d_train is None:
            d_train, d_test = a, b
        else:
            d_train += a
            d_test += b
    return d_train, d_test


def reference_weights(source_self, k_target, membership, inverse, beta):
    discrepancy = source_self - 2 * (k_target.mean(axis=0) @ membership)
    standardized = (discrepancy - discrepancy.mean()) / (discrepancy.std(ddof=1) + 1e-12)
    weight = np.exp(np.clip(-beta * standardized, -3, 3))
    weight = np.clip(weight / weight.mean(), 0.1, 4)[inverse]
    return weight / weight.mean()


def solve_kernel(kernel, targets, diagonal):
    a = np.array(kernel, dtype="float64", order="F", copy=True)
    a.flat[::len(a) + 1] += diagonal
    return cho_solve(cho_factor(a, overwrite_a=True, check_finite=False),
                     targets, check_finite=False)


def weighted_kernel_votes(kernels, labels, source_groups, target_groups, beta, train_weights=None):
    targets = np.eye(len(CLASSES))[labels]
    if train_weights is not None:
        train_weights = train_weights / train_weights.mean()
    if beta == 0:
        shrink = 1 if train_weights is None else 1 / train_weights
        votes = [softmax(4 * (k_test @ solve_kernel(k_train, targets, ridge * shrink)), axis=1)
                 for k_train, k_test in kernels for ridge in (0.01, 0.03)]
        return np.mean(votes, axis=0)

    groups, inverse = np.unique(source_groups, return_inverse=True)
    membership = np.eye(len(groups))[inverse]
    membership /= membership.sum(axis=0)
    jobs = [np.flatnonzero(target_groups == group) for group in np.unique(target_groups)]
    result = np.zeros((len(target_groups), len(CLASSES)))
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    with ThreadPoolExecutor(max_workers=min(cpus, 4)) as pool:
        for k_train, k_test in kernels:
            source_self = np.sum(membership * (k_train @ membership), axis=0)

            def predict(ix):
                cross = k_test[ix]
                w = reference_weights(source_self, cross, membership, inverse, beta)
                if train_weights is not None:
                    w = w * train_weights
                    w /= w.mean()
                p = np.zeros((len(ix), len(CLASSES)))
                for ridge in (0.01, 0.03):
                    coef = solve_kernel(k_train, targets, ridge / w)
                    p += softmax(4 * (cross @ coef), axis=1) / 4
                return ix, p

            for ix, p in pool.map(predict, jobs):
                result[ix] += p
    return result


def batch_kernel(train, test, name, train_weights=None):
    filters = base_sol.fit_csp_cov(train["C"], train["y"])
    train_parts, test_parts = group_blocks(train, filters), group_blocks(test, filters)
    d_train, d_test = distances(train_parts, test_parts, WEIGHTS[name])
    beta = {"base_cov": 1.0, "normalized": 0.0, "local_cov": 1.0}.get(name, 0.65)
    transform = covariance_average(test_parts, test["g"]) if name == "local_cov" else None

    def kernels():
        for gamma in (0.5, 1.0):
            cross = np.exp(-gamma * d_test)
            if transform is not None:
                cross = transform @ cross
            yield np.exp(-gamma * d_train), cross

    return weighted_kernel_votes(kernels(), train["y"], train["g"], test["g"], beta, train_weights)


def covariance_average(blocks, groups):
    """Shrink a kernel embedding toward nearby windows using signal features."""
    transform = np.eye(len(groups))
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        if len(rows) < 3:
            continue
        distance = 0.0
        for name, weight in (("R", 0.30), ("M", 0.35), ("S", 0.25), ("H", 0.10)):
            values = blocks[name][rows]
            distance += weight * cdist(values, values, "sqeuclidean") / values.shape[1]
        np.fill_diagonal(distance, np.inf)
        nearest = np.argsort(distance, axis=1)[:, :2]
        local = np.take_along_axis(distance, nearest, axis=1)
        typical = np.median(local[:, 0])
        strength = 0.38 * np.exp(-local / max(typical, 1e-8))
        transform[rows, rows] -= strength.sum(axis=1)
        transform[rows[:, None], rows[nearest]] = strength
    return transform


def prototype_kernel(train, test):
    """Average the crop-specific kernels so a recorded gesture contributes one target."""
    filters = base_sol.fit_csp_cov(train["C"], train["y"])
    source, target = group_blocks(train, filters), group_blocks(test, filters)
    draws = np.unique(train["batch"] // 100)
    order = np.lexsort((train["run"], train["g"], train["batch"] // 100))
    crop_rows = np.split(order, len(draws))
    reference = crop_rows[0]
    kernels = [[0.0, 0.0], [0.0, 0.0]]
    for rows in crop_rows:
        views = {name: values[rows] for name, values in source.items()}
        a, b = distances(views, target, WEIGHTS["hybrid"])
        for kernel, gamma in zip(kernels, (0.5, 1.0)):
            kernel[0] += np.exp(-gamma * a) / len(draws)
            kernel[1] += np.exp(-gamma * b) / len(draws)
    return weighted_kernel_votes(kernels, train["y"][reference], train["g"][reference],
                                 test["g"], beta=0.45)


def neighbor_average(probs, view, amount):
    out = probs.copy()
    for group in np.unique(view["g"]):
        mask = view["g"] == group
        if mask.sum() < 2:
            continue
        features = np.column_stack((view["R"][mask], view["M"][mask]))
        p = probs[mask]
        distance = cdist(features, features, "sqeuclidean") / features.shape[1]
        distance += 2 * cdist(np.sqrt(p), np.sqrt(p), "sqeuclidean")
        np.fill_diagonal(distance, np.inf)
        nearest = np.argsort(distance, axis=1)[:, :min(2, len(p) - 1)]
        top = np.sort(p, axis=1)[:, -2:]
        margin = top[:, 1] - top[:, 0]
        costs = np.take_along_axis(distance, nearest, axis=1)
        weight = np.exp(-2 * (costs - costs.min(axis=1, keepdims=True))) * (margin[nearest] + 0.05)
        weight /= weight.sum(axis=1, keepdims=True)
        out[mask] = (1 - amount) * p + amount * (p[nearest] * weight[:, :, None]).sum(axis=1)
    return out


def device_distance(x, y, imu_fraction):
    if imu_fraction is None:
        return squared_dist(x, y)
    emg, imu = device_modal_distances(x, y)
    return (1 - imu_fraction) * emg + imu_fraction * imu


def device_modal_distances(x, y):
    n = IMU_FEATURES
    return squared_dist(x[:, :-n], y[:, :-n]), squared_dist(x[:, -n:], y[:, -n:])


def device_modal_kernels(distances, gamma):
    emg, imu = distances
    joint = np.exp(-gamma * (0.75*emg + 0.25*imu))
    additive = 0.60*joint + 0.25*np.exp(-gamma*emg) + 0.15*np.exp(-gamma*imu)
    return joint, additive


def fit_device(view, imu_fraction=None, additive=False):
    scaler = StandardScaler().fit(view["S"])
    x = np.clip(scaler.transform(view["S"]), -6, 6)
    distances = device_modal_distances(x, x) if additive else device_distance(x, x, imu_fraction)
    targets = np.eye(len(CLASSES))[view["y"]]
    models = []
    for gamma, ridge in ((0.5, 0.15), (1.0, 0.07)):
        kernel = device_modal_kernels(distances, gamma)[1] if additive else np.exp(-gamma * distances)
        coef = solve_kernel(kernel, targets, ridge)
        models.append((gamma, coef))
        del kernel
    return dict(scaler=scaler, x=x, models=models, imu_fraction=imu_fraction, additive=additive)


def device_probabilities(model, features):
    target = np.clip(model["scaler"].transform(features), -6, 6)
    additive = model.get("additive", False)
    distances = (device_modal_distances(target, model["x"]) if additive else
                 device_distance(target, model["x"], model.get("imu_fraction")))
    probabilities = []
    for gamma, coef in model["models"]:
        kernel = device_modal_kernels(distances, gamma)[1] if additive else np.exp(-gamma * distances)
        probabilities.append(softmax(5 * (kernel @ coef), axis=1))
    return np.mean(probabilities, axis=0)


def classify_window(model, emg, imu):
    """Classify one centered, resampled EMG (256 × 8) and IMU (64 × 6) window."""
    emg = np.asarray(emg)
    imu = np.asarray(imu)
    features = standalone_features((emg - emg.mean(0))[None], (imu - imu.mean(0))[None])
    probabilities = device_probabilities(model, features)[0]
    return str(CLASSES[probabilities.argmax()]), dict(zip(CLASSES.tolist(), probabilities.tolist()))


def classify_samples(model, time, emg, imu, imu_new):
    """Apply the same resampling used in training to one recording window."""
    time = np.asarray(time, dtype="float64")
    emg = resample_rows(np.asarray(emg, dtype="float32"), 256)
    imu = np.asarray(imu, dtype="float32")
    fresh = np.asarray(imu_new) == 1
    if fresh.sum() >= 6:
        time, imu = time[fresh], imu[fresh]
    if time[-1] <= time[0]:
        time = time[0] + np.arange(len(time)) * 0.001
    grid = np.linspace(time[0], time[-1], 64)
    imu = np.column_stack([np.interp(grid, time, channel) for channel in imu.T]).astype("float32")
    return classify_window(model, emg, imu)


def boost_probabilities(train, target):
    from lightgbm import LGBMClassifier

    filters = base_sol.fit_csp_cov(train["C"], train["y"])
    train_parts = group_blocks(train, filters)
    test_parts = group_blocks(target, filters)
    probabilities = []
    for names in (BLOCKS, ("H", "C", "S")):
        x = np.column_stack([train_parts[name] for name in names])
        t = np.column_stack([test_parts[name] for name in names])
        classifier = LGBMClassifier(n_estimators=280, num_leaves=15, learning_rate=0.04,
                                    min_child_samples=35, reg_lambda=8, reg_alpha=0.15,
                                    colsample_bytree=0.40, subsample=0.85, subsample_freq=1,
                                    n_jobs=8, verbose=-1, random_state=42)
        classifier.fit(x, train["y"])
        probabilities.append(classifier.predict_proba(t))
    return np.mean(probabilities, axis=0)


def predict_variants(train, target, methods, device_models=None):
    device_models = {} if device_models is None else device_models
    output = {}
    for method in methods:
        now = time.monotonic()
        if method in DEVICE_METHODS:
            model = device_models.get(method)
            if model is None:
                model = fit_device(train, DEVICE_METHODS[method])
            output[method] = device_probabilities(model, target["S"])
        elif method == "boost":
            output[method] = boost_probabilities(train, target)
        elif method == "prototype":
            output[method] = prototype_kernel(train, target)
        else:
            raw = batch_kernel(train, target, method)
            output[method] = raw
            output[method + "_neighbors"] = neighbor_average(
                raw, target, 0.5 if method == "base_cov" else 0.30)
        print(f"{method}: {time.monotonic() - now:.1f}s", flush=True)
    if "hybrid" in output and "spatial" in output:
        output["multiview"] = 0.55 * output["hybrid"] + 0.45 * output["spatial"]
        output["multiview_neighbors"] = neighbor_average(output["multiview"], target, 0.30)
    if "multiview" in output and "device" in output:
        output["multiview_device"] = 0.80 * output["multiview"] + 0.20 * output["device"]
    if "multiview" in output and "boost" in output:
        output["multiview_boost"] = 0.75 * output["multiview"] + 0.25 * output["boost"]
        if "device" in output:
            output["all_signals"] = 0.67 * output["multiview"] + 0.23 * output["boost"] + 0.10 * output["device"]
    if "multiview" in output and "prototype" in output:
        output["crop_average"] = 0.65 * output["multiview"] + 0.35 * output["prototype"]
    if "base_cov" in output and "spatial" in output and "device" in output:
        output["covariance_fusion"] = (0.55 * output["base_cov"] + 0.35 * output["spatial"]
                                        + 0.10 * output["device"])
    if "base_cov" in output and "local_cov" in output:
        output["local_cov_fusion"] = 0.40 * output["base_cov"] + 0.60 * output["local_cov"]
    return output


def metrics(y, prediction, groups):
    guess = prediction.argmax(axis=1)
    values = [f1_score(y[groups == group], guess[groups == group], average="macro",
                       labels=np.arange(len(CLASSES)), zero_division=0)
              for group in np.unique(groups)]
    macro = f1_score(y, guess, average="macro")
    return macro, np.mean(values), np.quantile(values, 0.25)


def validate(train, seeds, folds, methods, report):
    rows = []
    for seed in seeds:
        view = load_view(seed)
        predictions = {}
        splitter = GroupKFold(folds)
        for fold, (_, ix) in enumerate(splitter.split(view["y"], groups=view["g"]), 1):
            held = np.unique(view["g"][ix])
            source = take_rows(train, ~np.isin(train["g"], held))
            target = take_rows(view, ix)
            print(f"crop {seed}, fold {fold}: {len(source['y'])} train, {len(ix)} held out {held}",
                  flush=True)
            for method, p in predict_variants(source, target, methods).items():
                predictions.setdefault(method, np.zeros((len(view["y"]), len(CLASSES))))[ix] = p
        for method, p in predictions.items():
            macro, mean, lower = metrics(view["y"], p, view["g"])
            rows.append((seed, method, macro, mean, lower))
            print(f"{seed} {method}: {macro:.5f} | recordings mean {mean:.5f} Q1 {lower:.5f}",
                  flush=True)
        np.savez_compressed(f"{report}_{seed}.npz",
                            **predictions, y=view["y"], g=view["g"])
        pd.DataFrame(rows, columns=["crop_seed", "model", "macro_f1", "file_mean", "file_q1"]
                     ).to_csv(f"{report}.csv", index=False)


def write_submissions(train, data, methods):
    test = load_view("test")
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    out = Path("predictions")
    out.mkdir(exist_ok=True)
    device_models = {name: fit_device(train, DEVICE_METHODS[name])
                     for name in methods if name in DEVICE_METHODS}
    predictions = predict_variants(train, test, methods, device_models)
    for method, probability in predictions.items():
        labels = pd.Series(CLASSES[probability.argmax(axis=1)], index=test["ids"])
        sub = sample.assign(gesture=sample["action_id"].map(labels))
        if len(labels) != len(sub) or sub["gesture"].isna().any():
            raise ValueError("Predictions must match every sample action exactly once")
        sub.to_csv(out / f"{method}.csv", index=False)
        print(f"{method}: {len(sub)} actions, {sub.gesture.value_counts().to_dict()}", flush=True)
    for name, model in device_models.items():
        joblib.dump(model, out / f"{name}.joblib", compress=3)
    np.savez_compressed(out / "probabilities.npz", **predictions, action_id=test["ids"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("validate", "predict"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--draws", type=int, choices=range(1, len(DRAWS) + 1), default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=VALIDATION)
    parser.add_argument("--folds", type=int, default=7)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--report", help="Output name for validation results")
    args = parser.parse_args()
    train = training_views(args.draws)
    if args.stage == "validate":
        report = args.report or f"validation_{args.draws}draws"
        validate(train, args.seeds, args.folds, args.methods, report)
    else:
        write_submissions(train, args.data, args.methods)


if __name__ == "__main__":
    main()
