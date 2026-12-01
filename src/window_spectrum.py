"""Independent-window hand gesture classification from EMG spectra and IMU motion."""

import argparse
import os
from pathlib import Path

from catboost import CatBoostClassifier
import joblib
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold

import aura_io
import batch_solution as batch
from bundle_inference import classify_samples as classify_device
from dehum import dehum
import fit
from recording_diffusion import current_validation


RAW = Path(os.environ.get("AURA_RAW_ROOT", "../nov23"))
HUM = Path(os.environ.get("AURA_HUM_ROOT", "../nov25"))
SEEDS = (777, 888, 5151)
BANDS = ((12, 27), (27, 45), (45, 64), (64, 87))
FS = 256 / 1.4
FILTERS = tuple(signal.butter(3, band, fs=FS, btype="bandpass", output="sos") for band in BANDS)
UPPER = np.triu_indices(8, k=1)


def channel_shape(log_values):
    centered = log_values - log_values.mean(axis=1, keepdims=True)
    fourier = np.abs(np.fft.rfft(centered, axis=1))[:, 1:] / centered.shape[1]
    return centered, np.column_stack((np.sort(centered, axis=1), fourier))


def emg_features(emg):
    axis_features, rotation_features = [], []
    powers, patterns = [], []
    for sos in FILTERS:
        filtered = signal.sosfiltfilt(sos, emg, axis=1)
        power = np.maximum(np.mean(filtered**2, axis=1), 1e-12)
        powers.append(np.log(power))
        centered, invariant = channel_shape(powers[-1])
        patterns.append(centered)
        axis_features.append(centered)
        rotation_features.append(invariant)

        norm = np.sqrt(power)[:, None, :]
        standardized = filtered / norm
        covariance = standardized.transpose(0, 2, 1) @ standardized / filtered.shape[1]
        axis_features.append(covariance[:, UPPER[0], UPPER[1]])
        rotation_features.append(np.linalg.eigvalsh(covariance))
        for offset in range(1, 5):
            ring_corr = covariance[:, np.arange(8), (np.arange(8) + offset) % 8]
            rotation_features.append(np.column_stack((ring_corr.mean(axis=1), ring_corr.std(axis=1))))

        temporal = np.mean(filtered.reshape(len(emg), 4, 64, 8)**2, axis=2) / power[:, None, :]
        axis_features.append(temporal.reshape(len(emg), -1))
        rotation_features.append(np.column_stack((np.median(temporal, axis=2),
                                                  np.quantile(temporal, 0.9, axis=2))))
        # Fourth moment records intermittent motor-unit bursts independent of gain.
        kurtosis = np.log1p(np.mean(standardized**4, axis=1))
        rotation_features.append(np.sort(kurtosis, axis=1))

    log_power = np.stack(powers, axis=1)
    relative = log_power - log_power.mean(axis=1, keepdims=True)
    for band_ratio in relative.transpose(1, 0, 2):
        axis_features.append(band_ratio)
        rotation_features.append(np.sort(band_ratio, axis=1))
    for a, b in zip(patterns[:-1], patterns[1:]):
        denominator = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-6)
        ring = np.column_stack([(a * np.roll(b, k, axis=1)).sum(axis=1) / denominator for k in range(8)])
        rotation_features.append(ring)
    return np.column_stack(axis_features), np.column_stack(rotation_features)


def imu_features(imu):
    """Use axis direction, movement energy, onset, and signed angular excursion."""
    features = []
    for values in (imu[:, :, :3], imu[:, :, 3:]):
        derivative = np.diff(values, axis=1)
        features.extend((np.log1p(np.std(values, axis=1)),
                         np.log1p(np.mean(np.abs(derivative), axis=1))))
        scale = np.sqrt(np.maximum(np.mean(values**2, axis=1), 1e-12))
        covariance = values.transpose(0, 2, 1) @ values / values.shape[1]
        correlation = covariance / (scale[:, :, None] * scale[:, None, :])
        features.append(correlation[:, (0, 0, 1), (1, 2, 2)])
        magnitude = np.linalg.norm(values, axis=2)
        excursion = np.cumsum(values, axis=1) * (1.4 / values.shape[1])
        features.append(np.arcsinh(excursion[:, np.array([15, 31, 47]), :]).reshape(len(imu), -1))
        features.append(np.log1p(np.max(np.abs(excursion), axis=1)))
        for part in np.array_split(magnitude, 4, axis=1):
            features.append(np.log1p(np.column_stack((part.mean(axis=1), part.max(axis=1)))))
        features.append(np.log1p(np.quantile(magnitude, (0.2, 0.5, 0.9), axis=1).T))
    return np.column_stack(features)


def sensor_coupling(emg, imu):
    power = np.mean(emg.reshape(len(emg), 64, 4, 8)**2, axis=2)
    typical = np.maximum(power.mean(axis=1, keepdims=True), 1e-12)
    envelope = np.sqrt(power / typical)
    envelope = np.stack((np.median(envelope, axis=2), np.max(envelope, axis=2)), axis=2)
    movement = np.concatenate((imu,
                               np.linalg.norm(imu[:, :, :3], axis=2, keepdims=True),
                               np.linalg.norm(imu[:, :, 3:], axis=2, keepdims=True)), axis=2)
    blocks = []
    for a, b in ((envelope, movement), (envelope[:, :-4], movement[:, 4:]),
                 (envelope[:, 4:], movement[:, :-4])):
        a = a - a.mean(axis=1, keepdims=True)
        b = b - b.mean(axis=1, keepdims=True)
        scale = np.linalg.norm(a, axis=1)[:, :, None] * np.linalg.norm(b, axis=1)[:, None, :]
        cross = a.transpose(0, 2, 1) @ b / np.maximum(scale, 1e-12)
        blocks.append(cross.reshape(len(emg), -1))
    return np.column_stack(blocks)


def features(emg, imu):
    indexed, invariant = emg_features(emg)
    motion = imu_features(imu)
    coupling = sensor_coupling(emg, imu)
    return (np.column_stack((indexed, invariant, motion, coupling)).astype(np.float32),
            np.column_stack((invariant, motion, coupling)).astype(np.float32))


def load_pair(name):
    with np.load(RAW / name) as saved:
        raw = dict(saved)
    with np.load(HUM / name) as saved:
        hum = dict(saved)
    keys = ("subj", "run", "y", "off") if "y" in raw else ("ids", "files")
    if not all(np.array_equal(raw[key], hum[key]) for key in keys):
        raise ValueError(f"Raw and filtered windows differ in order: {name}")
    return raw, hum


def features_for_views(views):
    matrices = [features(view["emg"], view["imu"]) for view in views]
    return tuple(np.stack(branches) for branches in zip(*matrices))


def contextual_features(views, matrices, entries):
    output = []
    for i, view in enumerate(views):
        groups = view["subj"] if "subj" in view else view["files"]
        level = np.log(np.maximum(np.mean(view["emg"][entries]**2, axis=1), 1e-12))
        level = np.column_stack((level, np.median(level, axis=1), np.max(level, axis=1)))
        ring = matrices[1][i, entries]
        ranked = batch.ranknorm(np.column_stack((ring, level)), groups[entries])
        output.append(np.column_stack((ring, ranked)).astype(np.float32))
    return np.stack(output)


def train(matrices, entries, labels, threads):
    indexed, invariant = matrices
    y = np.tile(labels[entries], 2)
    full = CatBoostClassifier(
        iterations=550, depth=5, learning_rate=0.05, l2_leaf_reg=8,
        thread_count=threads, random_seed=451, verbose=False, allow_writing_files=False,
    )
    ring = ExtraTreesClassifier(
        n_estimators=400, min_samples_leaf=3, max_features=0.45,
        n_jobs=threads, random_state=451, class_weight="balanced",
    )
    full.fit(indexed[:, entries].reshape(len(y), -1), y)
    ring.fit(invariant[:, entries].reshape(len(y), -1), y)
    return full, ring


def train_contextual(features, labels, threads):
    model = CatBoostClassifier(
        iterations=500, depth=5, learning_rate=0.05, l2_leaf_reg=8,
        thread_count=threads, random_seed=921, verbose=False, allow_writing_files=False,
    )
    model.fit(features.reshape(2 * len(labels), -1), np.tile(labels, 2))
    return model


def predict_contextual(model, features):
    return model.predict_proba(features.reshape(-1, features.shape[-1])).reshape(
        2, features.shape[1], -1).mean(axis=0)


def predict(model, matrices):
    models = ("spectral_boost", "spectral_ring")
    result = {}
    for name, learner, block in zip(models, model, matrices):
        n_views, n_windows, n_features = block.shape
        values = learner.predict_proba(block.reshape(-1, n_features))
        result[name] = values.reshape(n_views, n_windows, -1).mean(axis=0)
    result["spectral_mean"] = 0.5 * (result["spectral_boost"] + result["spectral_ring"])
    return result


def validate(raw, hum, matrices, output, threads):
    draws = [batch.draw_indices(raw, seed) for seed in range(100, 103)]
    entries = np.concatenate(draws)
    views = (raw, hum)
    contextual_source = np.concatenate([contextual_features(views, matrices, draw) for draw in draws], axis=1)
    target_rows = [batch.draw_indices(raw, seed) for seed in SEEDS]
    contextual_target = [contextual_features(views, matrices, ix) for ix in target_rows]
    first = target_rows[0]
    labels, groups = raw["y"][first], raw["subj"][first]
    for indices in target_rows[1:]:
        if not all(np.array_equal(raw[key][indices], raw[key][first]) for key in ("y", "subj", "run")):
            raise ValueError("Validation crops differ in recording, gesture, or action order")
    predictions = {}
    for fold, (_, held_rows) in enumerate(GroupKFold(7).split(labels, groups=groups), 1):
        train_mask = ~np.isin(raw["subj"][entries], groups[held_rows])
        source = entries[train_mask]
        model = train(matrices, source, raw["y"], threads)
        target = np.concatenate([indices[held_rows] for indices in target_rows])
        scores = predict(model, tuple(x[:, target] for x in matrices))
        context_model = train_contextual(contextual_source[:, train_mask], raw["y"][source], threads)
        scores["spectral_recording"] = predict_contextual(
            context_model, np.concatenate([x[:, held_rows] for x in contextual_target], axis=1))
        for name, probability in scores.items():
            if name not in predictions:
                predictions[name] = np.empty((len(SEEDS), len(labels), len(fit.CLASSES)))
            predictions[name][:, held_rows] = probability.reshape(len(SEEDS), len(held_rows), -1)
        print(f"Fold {fold}/7 finished", flush=True)

    rows = []
    for i, seed in enumerate(SEEDS):
        with np.load(HUM / "device_dehum" / f"validation_{seed}.npz") as saved:
            if not (np.array_equal(labels, saved["y"]) and np.array_equal(groups, saved["g"])):
                raise ValueError("Reference predictions differ in training action order")
            device = saved["device_hum50_additive"]
        scores = {name: p[i] for name, p in predictions.items()}
        scores["device"] = device
        scores["device_spectrum25"] = 0.75 * device + 0.25 * scores["spectral_mean"]
        scores["device_spectrum50"] = 0.50 * device + 0.50 * scores["spectral_mean"]
        incumbent = current_validation(seed, labels, groups)
        scores["incumbent"] = incumbent
        scores["recording_spectrum25"] = 0.75 * incumbent + 0.25 * scores["spectral_recording"]
        scores["recording_spectrum50"] = 0.50 * incumbent + 0.50 * scores["spectral_recording"]
        for name, p in scores.items():
            rows.append((seed, name, *fit.metrics(labels, p, groups)))
        np.savez_compressed(output / f"validation_{seed}.npz", **scores, y=labels, g=groups)
    frame = pd.DataFrame(rows, columns=["crop", "model", "macro_f1", "recording_mean", "recording_q1"])
    frame.to_csv(output / "validation.csv", index=False)
    summary = frame.groupby("model").agg(macro_mean=("macro_f1", "mean"),
                                         macro_min=("macro_f1", "min"),
                                         recording_mean=("recording_mean", "mean"),
                                         recording_q1=("recording_q1", "mean"))
    summary = summary.sort_values("macro_mean", ascending=False)
    summary.to_csv(output / "summary.csv")
    print(summary.round(5).to_string(), flush=True)


def device_views(time, emg, imu, imu_new):
    """Prepare the raw and filtered views of one device window."""
    frame = pd.DataFrame(np.column_stack((time, emg, imu, imu_new)),
                         columns=["t", *aura_io.EMG, *aura_io.IMU, "imu_new"])
    movement = aura_io.centre(aura_io.imu_from_block(frame))[None]
    return (
        {"emg": aura_io.centre(aura_io.emg_from_block(frame))[None], "imu": movement},
        {"emg": aura_io.centre(aura_io.resample_rows(dehum(np.asarray(emg)), 256))[None],
         "imu": movement},
    )


def window_probabilities(model, time, emg, imu, imu_new):
    """Return the spectral models' probabilities for a single window."""
    views = device_views(time, emg, imu, imu_new)
    return {name: p[0] for name, p in predict(model, features_for_views(views)).items()}


def classify_samples(model, time, emg, imu, imu_new, *, device=None, spectral_share=1.0):
    """Classify one raw 1.4-second Aura window, with an optional device-kernel component."""
    p = window_probabilities(model, time, emg, imu, imu_new)["spectral_mean"]
    if device is not None:
        _, reference = classify_device(device, time, emg, imu, imu_new)
        fixed = np.array([reference[name] for name in fit.CLASSES])
        p = (1 - spectral_share) * fixed + spectral_share * p
    return str(fit.CLASSES[p.argmax()]), dict(zip(fit.CLASSES, p.tolist()))


def replay(model, device, expected, ids):
    submission_rows = pd.Series(np.arange(len(ids)), index=ids)
    counts = {}
    for path in sorted((RAW / "cache").glob("test_*.parquet")):
        for action, frame in pd.read_parquet(path).groupby("action_id", sort=False):
            values = (frame["t"].to_numpy(), frame[aura_io.EMG].to_numpy(),
                      frame[aura_io.IMU].to_numpy(), frame["imu_new"].to_numpy())
            results = window_probabilities(model, *values)
            _, device_probability = classify_device(device, *values)
            reference = np.array([device_probability[name] for name in fit.CLASSES])
            results["device_spectrum25"] = 0.75 * reference + 0.25 * results["spectral_mean"]
            results["device_spectrum50"] = 0.50 * reference + 0.50 * results["spectral_mean"]
            row = submission_rows.loc[action]
            for name, p in results.items():
                if p.argmax() != expected[name][row].argmax():
                    raise ValueError(f"{name} gave a different prediction when replaying action {action}")
                counts[name] = counts.get(name, 0) + 1
    if len(counts) != 5 or any(value != len(ids) for value in counts.values()):
        raise ValueError(f"Unexpected independent replay counts: {counts}")
    return pd.Series(counts, name="actions")


def train_final(raw, hum, matrices, data, output, threads):
    draws = [batch.draw_indices(raw, seed) for seed in range(100, 106)]
    entries = np.concatenate(draws)
    model = train(matrices, entries, raw["y"], threads)
    for learner in model:
        if hasattr(learner, "n_jobs"):
            learner.n_jobs = 1
    raw_test, hum_test = load_pair("test_windows.npz")
    ids = raw_test["ids"]
    test_views = (raw_test, hum_test)
    test_matrices = features_for_views(test_views)
    scores = predict(model, test_matrices)
    contextual_source = np.concatenate([contextual_features((raw, hum), matrices, draw)
                                        for draw in draws], axis=1)
    context_model = train_contextual(contextual_source, raw["y"][entries], threads)
    scores["spectral_recording"] = predict_contextual(
        context_model, contextual_features(test_views, test_matrices, np.arange(len(ids))))
    with np.load(HUM / "predictions" / "device_hum50_additive_probabilities.npz") as saved:
        if not np.array_equal(saved["action_id"], ids):
            raise ValueError("Device test predictions differ in action order")
        device = saved["p"]
    scores["device_spectrum25"] = 0.75 * device + 0.25 * scores["spectral_mean"]
    scores["device_spectrum50"] = 0.50 * device + 0.50 * scores["spectral_mean"]
    with np.load(HUM / "predictions" / "grid_w00_h50_probabilities.npz") as saved:
        if not np.array_equal(saved["action_id"], ids):
            raise ValueError("Current best test predictions differ in action order")
        incumbent = saved["p"]
    scores["recording_spectrum25"] = 0.75 * incumbent + 0.25 * scores["spectral_recording"]
    scores["recording_spectrum50"] = 0.50 * incumbent + 0.50 * scores["spectral_recording"]
    np.savez_compressed(output / "probabilities.npz", **scores, action_id=ids)
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    for name, p in scores.items():
        labels = pd.Series(fit.CLASSES[p.argmax(axis=1)], index=ids)
        decision = sample.assign(gesture=sample["action_id"].map(labels))
        if len(labels) != len(decision) or decision["gesture"].isna().any():
            raise ValueError("Expected one prediction for each competition action")
        decision.to_csv(output / f"aura_{name}.csv", index=False)
    model_file = output / "spectral_live.joblib"
    joblib.dump(model, model_file, compress=3)
    joblib.dump(context_model, output / "spectral_recording.joblib", compress=3)
    print(f"Wrote predictions for {len(ids)} actions", flush=True)
    live_model = joblib.load(model_file)
    device_model = joblib.load(HUM / "predictions" / "device_blend_live.joblib")
    counts = replay(live_model, device_model, scores, ids)
    counts.rename_axis("model").to_csv(output / "replay.csv")
    print(counts.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("validate", "predict"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("window_spectrum"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    raw, hum = load_pair("training_windows.npz")
    matrices = features_for_views((raw, hum))
    if args.stage == "validate":
        validate(raw, hum, matrices, args.output, threads)
    else:
        train_final(raw, hum, matrices, args.data, args.output, threads)
