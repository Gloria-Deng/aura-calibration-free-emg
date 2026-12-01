"""Circular-electrode-shift invariant kernel for the existing device representation.

The unshifted arm reproduces the previous single-window noise kernel exactly.
The invariant arm averages RBF modal kernels over relative circular channel
shifts; no test labels, class counts, action order, or quotas are used.
"""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
from scipy import signal
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from aura_linear_core import PINCH, SEEDS, current_validation, metrics


DRAWS = (100, 101, 102, 103, 104, 105)
CLASSES = np.array(["rest", "fist", "open", "point", "pinch", "thumb-up"])
UPPER = np.triu_indices(8)
IMU_FEATURES = 28
SHIFTS = (0, 1, -1)


def draw_indices(data, seed):
    rng = np.random.RandomState(seed)
    keys = np.stack([data["subj"], data["run"]], axis=1)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    return np.array([rng.choice(np.flatnonzero(inverse == group))
                     for group in range(inverse.max() + 1)])


def amplitude_shape(x):
    power = np.maximum(np.mean(x ** 2, axis=1), 1e-12)
    level = np.log(power)
    return np.column_stack((level - level.mean(axis=1, keepdims=True),
                            np.sort(level, axis=1) - level.mean(axis=1, keepdims=True)))


def covariance_shape(x):
    centered = x - x.mean(axis=1, keepdims=True)
    covariance = centered.transpose(0, 2, 1) @ centered / x.shape[1]
    scale = np.maximum(np.trace(covariance, axis1=1, axis2=2), 1e-12)
    covariance = covariance / scale[:, None, None] + 0.002 * np.eye(8)
    values, vectors = np.linalg.eigh(covariance)
    log_covariance = (vectors * np.log(values)[:, None, :]) @ vectors.transpose(0, 2, 1)
    return log_covariance[:, UPPER[0], UPPER[1]]


def standalone_features(emg, imu):
    features = []
    band_power = []
    fs = 256 / 1.4
    for low, high in ((12, 82), (18, 43), (48, 81)):
        sos = signal.butter(3, (low, high), fs=fs, btype="bandpass", output="sos")
        filtered = signal.sosfiltfilt(sos, emg, axis=1)
        band_power.append(np.maximum(np.mean(filtered ** 2, axis=1), 1e-12))
        features.extend((amplitude_shape(filtered), covariance_shape(filtered)))
        for part in np.array_split(filtered, 3, axis=1):
            features.append(covariance_shape(part))
        density = np.mean(filtered ** 2, axis=(1, 2), keepdims=True)
        envelope = np.abs(filtered) / np.sqrt(np.maximum(density, 1e-12))
        envelope = signal.sosfiltfilt(signal.butter(2, 7, fs=fs, output="sos"), envelope, axis=1)
        features.append(covariance_shape(envelope))
        total = np.maximum(np.sum(filtered ** 2, axis=(1, 2)), 1e-12)
        for part in np.array_split(filtered, 4, axis=1):
            features.append(np.sum(part ** 2, axis=1) / total[:, None])
    low, high = band_power[1:]
    features.append(np.log(low) - np.log(high))
    features.append((np.log(low.sum(axis=1)) - np.log(high.sum(axis=1)))[:, None])
    for channels in (imu[:, :, :3], imu[:, :, 3:]):
        magnitude = np.linalg.norm(channels, axis=2)
        acceleration = np.linalg.norm(np.diff(channels, axis=1), axis=2)
        values = [np.mean(magnitude, axis=1), np.std(magnitude, axis=1),
                  np.quantile(magnitude, 0.9, axis=1), np.mean(acceleration, axis=1)]
        features.append(np.log1p(np.column_stack(values)))
        features.append(np.log1p(np.std(channels, axis=1)))
        features.append(np.log1p(np.mean(np.abs(np.diff(channels, axis=1)), axis=1)))
        excursion = np.cumsum(channels, axis=1) * (1.4 / channels.shape[1])
        features.append(np.log1p(np.max(np.linalg.norm(excursion, axis=2), axis=1))[:, None])
        scatter = channels.transpose(0, 2, 1) @ channels
        eigenvalues = np.linalg.eigvalsh(scatter).clip(min=0)
        features.append(eigenvalues / np.maximum(eigenvalues.sum(axis=1, keepdims=True), 1e-12))
    return np.column_stack(features).astype(np.float32)


def quiet_covariance(frames):
    power = np.diagonal(frames, axis1=-2, axis2=-1)
    normalizer = np.maximum(np.median(power, axis=-2, keepdims=True), 1e-12)
    activity = np.sort(power / normalizer, axis=-1)[..., -3:].mean(axis=-1)
    weights = (1.0 + activity) ** -3
    noise = np.einsum("...f,...fij->...ij", weights, frames) / weights.sum(axis=-1)[..., None, None]
    scale = np.maximum(np.trace(noise, axis1=-2, axis2=-1) / noise.shape[-1], 1e-12)
    return 0.85 * noise + 0.15 * scale[..., None, None] * np.eye(noise.shape[-1])


def denoise(emg):
    referenced = emg - np.median(emg, axis=2, keepdims=True)
    band = signal.butter(3, (18, 79), fs=emg.shape[1] / 1.4, btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(band, referenced, axis=1)
    frames = filtered.reshape(len(emg), 16, emg.shape[1] // 16, emg.shape[2])
    frame_covariance = np.swapaxes(frames, -2, -1) @ frames / frames.shape[-2]
    noise = quiet_covariance(frame_covariance)
    values, axes = np.linalg.eigh(noise)
    transposed = axes.swapaxes(-2, -1)
    root = (axes * np.sqrt(values)[..., None, :]) @ transposed
    inverse = (axes / np.sqrt(values)[..., None, :]) @ transposed
    strength, basis = np.linalg.eigh(inverse @ frame_covariance.mean(axis=1) @ inverse)
    gain = np.sqrt(np.clip(1 - 0.75 / np.maximum(strength, 0.75), 0.25, 1))
    transform = inverse @ ((basis * gain[:, None, :]) @ basis.swapaxes(-2, -1)) @ root
    result = (referenced @ transform).astype(emg.dtype)
    return result - result.mean(axis=1, keepdims=True)


def squared_dist(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return np.maximum(np.sum(x * x, axis=1)[:, None] + np.sum(y * y, axis=1)[None, :]
                      - 2 * (x @ y.T), 0) / x.shape[1]


def device_modal_distances(x, y):
    return (squared_dist(x[:, :-IMU_FEATURES], y[:, :-IMU_FEATURES]),
            squared_dist(x[:, -IMU_FEATURES:], y[:, -IMU_FEATURES:]))


def device_modal_kernels(distances, gamma):
    emg, imu = distances
    joint = np.exp(-gamma * (0.75 * emg + 0.25 * imu))
    return 0.60 * joint + 0.25 * np.exp(-gamma * emg) + 0.15 * np.exp(-gamma * imu)


def solve_kernel(kernel, targets, diagonal):
    matrix = np.array(kernel, dtype=np.float64, order="F", copy=True)
    matrix.flat[::len(matrix) + 1] += diagonal
    return cho_solve(cho_factor(matrix, overwrite_a=True, check_finite=False),
                     targets, check_finite=False)


def shift_features(raw):
    crops = [draw_indices(raw, seed) for seed in (*DRAWS[:3], *SEEDS)]
    labels, groups = raw["y"][crops[0]], raw["subj"][crops[0]]
    for crop in crops[1:]:
        if not all(np.array_equal(raw[key][crop], raw[key][crops[0]]) for key in ("y", "subj", "run")):
            raise ValueError("Crops do not contain the same ordered actions")
    needed = np.unique(np.concatenate(crops))
    emg, imu = raw["emg"][needed], raw["imu"][needed]
    blocks = []
    for shift in SHIFTS:
        began = time.monotonic()
        shifted = denoise(np.roll(emg, shift, axis=2))
        block = standalone_features(shifted, imu)
        blocks.append(block)
        print(f"features shift {shift}: {block.shape} in {time.monotonic() - began:.1f}s", flush=True)
    features = np.stack(blocks)
    indices = [np.searchsorted(needed, crop) for crop in crops]
    return features, indices, labels, groups


def kernels(source, target, gamma):
    return device_modal_kernels(device_modal_distances(source, target), gamma)


def predict_fold(features, indices, labels, train, held):
    source = [np.concatenate([features[s, indices[crop][train]] for crop in range(3)], axis=0)
              for s in range(len(SHIFTS))]
    targets = [[features[s, indices[3 + crop][held]] for s in range(len(SHIFTS))]
               for crop in range(len(SEEDS))]
    scaler = StandardScaler().fit(source[0])
    source = [np.clip(scaler.transform(block), -6, 6) for block in source]
    targets = [[np.clip(scaler.transform(block), -6, 6) for block in crop] for crop in targets]
    y = np.tile(labels[train], 3)
    onehot = np.eye(len(CLASSES))[y]
    output = {name: np.zeros((len(SEEDS), len(labels), len(CLASSES))) for name in
              ("shift0", "shift_invariant", "shift_tta")}
    for gamma in (0.5, 1.0):
        train_kernels = [[kernels(source[s], source[t], gamma) for t in range(len(SHIFTS))]
                         for s in range(len(SHIFTS))]
        cross_kernels = [[[kernels(target[s], source[t], gamma) for t in range(len(SHIFTS))]
                          for s in range(len(SHIFTS))] for target in targets]
        invariant_train = np.mean([block for row in train_kernels for block in row], axis=0)
        invariant_train = 0.5 * (invariant_train + invariant_train.T)
        for ridge in (0.15, 0.07):
            base_coef = solve_kernel(train_kernels[0][0], onehot, ridge)
            invariant_coef = solve_kernel(invariant_train, onehot, ridge)
            for crop in range(len(SEEDS)):
                base = softmax(5 * (cross_kernels[crop][0][0] @ base_coef), axis=1)
                tta = np.mean([softmax(5 * (cross_kernels[crop][s][0] @ base_coef), axis=1)
                               for s in range(len(SHIFTS))], axis=0)
                invariant_cross = np.mean([block for row in cross_kernels[crop] for block in row], axis=0)
                invariant = softmax(5 * (invariant_cross @ invariant_coef), axis=1)
                output["shift0"][crop, held] += base / 4
                output["shift_tta"][crop, held] += tta / 4
                output["shift_invariant"][crop, held] += invariant / 4
    return output


def validate(root, output):
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "shift_features.npz"
    if cache.exists():
        with np.load(cache) as stored:
            features = stored["features"]
            indices = [stored[f"index_{seed}"] for seed in (*DRAWS[:3], *SEEDS)]
        with np.load(root / "nov25/training_windows.npz") as stored:
            raw = {key: stored[key] for key in stored.files}
        validation_indices = draw_indices(raw, SEEDS[0])
        labels, groups = raw["y"][validation_indices], raw["subj"][validation_indices]
        print("loaded cached shift features", flush=True)
    else:
        with np.load(root / "nov25/training_windows.npz") as stored:
            raw = {key: stored[key] for key in stored.files}
        features, indices, labels, groups = shift_features(raw)
        np.savez_compressed(cache, features=features,
                            **{f"index_{seed}": index for seed, index in zip((*DRAWS[:3], *SEEDS), indices)})
    prediction = {name: np.empty((len(SEEDS), len(labels), len(CLASSES)), dtype=np.float32)
                  for name in ("shift0", "shift_invariant", "shift_tta")}
    for fold, (train, held) in enumerate(GroupKFold(7).split(labels, groups=groups), 1):
        began = time.monotonic()
        result = predict_fold(features, indices, labels, train, held)
        for name, values in result.items():
            prediction[name][:, held] = values[:, held]
        print(f"fold {fold}/7 completed in {time.monotonic() - began:.1f}s", flush=True)

    rows = []
    for crop, seed in enumerate(SEEDS):
        incumbent = current_validation(root, seed, labels, groups)
        values = {"incumbent": incumbent, **{name: prediction[name][crop] for name in prediction}}
        for name in prediction:
            for weight in (0.10, 0.20, 0.30):
                values[f"{name}_blend{int(weight * 100)}"] = (
                    (1 - weight) * incumbent + weight * prediction[name][crop])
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
        print("%-28s mean %.5f min %.5f q1 %.5f pinch %.5f" % row, flush=True)
    with (root / "nov27/electrode_shift/validation.csv").open(encoding="utf-8") as stream:
        expected = [row for row in csv.DictReader(stream)
                    if row["shift"] == "0" and row["model"] == "noise_kernel"]
    actual = [row for row in rows if row[1] == "shift0"]
    if not np.allclose([row[2] for row in actual], [float(row["macro_f1"]) for row in expected],
                       atol=1e-12, rtol=0):
        raise ValueError("Shift-zero control did not reproduce the previous kernel exactly")
    print("CONTROL_EXACT", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("shift_kernel"))
    args = parser.parse_args()
    validate(args.root.resolve(), args.output.resolve())
