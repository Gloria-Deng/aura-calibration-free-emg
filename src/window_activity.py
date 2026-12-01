"""Separate muscle activity detection from the choice of an active gesture."""

import argparse
import os
from pathlib import Path

from catboost import CatBoostClassifier
import joblib
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold

import aura_io
import batch_solution as batch
from bundle_inference import classify_samples as classify_device
import fit
from recording_diffusion import current_validation
from window_spectrum import FS, HUM, RAW, SEEDS, device_views, features, load_pair


REST = int(np.flatnonzero(fit.CLASSES == "rest")[0])
CLASSES = np.arange(len(fit.CLASSES))
PASSBAND = signal.butter(3, (18, 85), fs=FS, btype="bandpass", output="sos")


def activity_features(emg):
    """Describe local contraction bursts relative to the window's own signal floor."""
    filtered = signal.sosfiltfilt(PASSBAND, emg, axis=1)
    common = np.median(filtered, axis=2, keepdims=True)
    residual = filtered - common
    energy = np.mean(residual.reshape(len(emg), 16, 16, 8)**2, axis=2)
    floor = np.quantile(energy, 0.20, axis=1, keepdims=True).clip(min=1e-12)
    relative = np.log1p(energy / floor)
    spatial = [
        np.sort(np.median(relative, axis=1), axis=1),
        np.sort(np.quantile(relative, 0.90, axis=1), axis=1),
        np.sort(np.mean(np.abs(np.diff(relative, axis=1)), axis=1), axis=1),
    ]
    peaks = np.sort(relative, axis=2)[:, :, -2:].mean(axis=2)
    broad = np.median(relative, axis=2)
    temporal = [np.column_stack([values.mean(axis=1), values.std(axis=1),
                                 np.mean(np.abs(np.diff(values, axis=1)), axis=1)])
                for values in (peaks, broad, peaks - broad)]
    common_ratio = np.mean(common**2, axis=(1, 2)) / np.maximum(
        np.mean(filtered**2, axis=(1, 2)), 1e-12)
    return np.column_stack((*spatial, *temporal, common_ratio)).astype(np.float32)


def input_matrices(views):
    activity, shape = [], []
    for view in views:
        emg, imu = view["emg"], view["imu"]
        indexed, invariant = features(emg, imu)
        activity.append(np.column_stack((activity_features(emg), invariant)))
        shape.append(indexed)
    return np.stack(activity), np.stack(shape)


def train(matrices, entries, y, threads):
    activity, shape = (block[:, entries].reshape(2 * len(entries), -1) for block in matrices)
    labels = np.tile(y[entries], 2)
    active = labels != REST
    detector = CatBoostClassifier(
        iterations=280, depth=4, learning_rate=0.065, l2_leaf_reg=8,
        thread_count=threads, random_seed=29, verbose=False, allow_writing_files=False,
    )
    gesture = CatBoostClassifier(
        iterations=350, depth=5, learning_rate=0.06, l2_leaf_reg=8,
        thread_count=threads, random_seed=53, verbose=False, allow_writing_files=False,
    )
    detector.fit(activity, active.astype(int))
    gesture.fit(shape[active], labels[active])
    return detector, gesture


def probabilities(model, matrices, threads):
    detector, gesture = model
    activity, shape = (block.reshape(-1, block.shape[-1]) for block in matrices)
    active = detector.predict_proba(activity, thread_count=threads)[:, 1]
    conditional = gesture.predict_proba(shape, thread_count=threads)
    p = np.empty((len(active), len(CLASSES)))
    p[:, REST] = 1 - active
    p[:, gesture.classes_] = active[:, None] * conditional
    return p.reshape(2, -1, len(CLASSES)).mean(axis=0)


def independent_variants(p, device):
    return {
        "activity": p,
        "device_activity25": 0.75 * device + 0.25 * p,
        "device_activity50": 0.50 * device + 0.50 * p,
    }


def variants(p, device, recording):
    return {
        **independent_variants(p, device),
        "recording_activity15": 0.85 * recording + 0.15 * p,
        "recording_activity30": 0.70 * recording + 0.30 * p,
    }


def validate(raw, matrices, output, threads):
    entries = np.concatenate([batch.draw_indices(raw, seed) for seed in range(100, 103)])
    crops = [batch.draw_indices(raw, seed) for seed in SEEDS]
    labels = raw["y"][crops[0]]
    groups = raw["subj"][crops[0]]
    for crop in crops[1:]:
        if any(not np.array_equal(raw[key][crop], raw[key][crops[0]]) for key in ("y", "subj", "run")):
            raise ValueError("Validation crops differ in recording, gesture, or action order")
    predicted = np.zeros((len(crops), len(labels), len(CLASSES)))
    for fold, (_, held) in enumerate(GroupKFold(7).split(labels, groups=groups), 1):
        source = entries[~np.isin(raw["subj"][entries], groups[held])]
        model = train(matrices, source, raw["y"], threads)
        target = np.concatenate([crop[held] for crop in crops])
        p = probabilities(model, tuple(block[:, target] for block in matrices), threads)
        predicted[:, held] = p.reshape(len(crops), len(held), -1)
        print(f"Fold {fold}/7 finished", flush=True)

    rows, confusions = [], []
    for index, seed in enumerate(SEEDS):
        with np.load(HUM / "device_dehum" / f"validation_{seed}.npz") as saved:
            if not (np.array_equal(labels, saved["y"]) and np.array_equal(groups, saved["g"])):
                raise ValueError(f"Device reference actions differ for crop {seed}")
            device = saved["device_hum50_additive"]
        recording = current_validation(seed, labels, groups)
        predictions = {"device": device, "grid00": recording,
                       **variants(predicted[index], device, recording)}
        for name, p in predictions.items():
            rows.append((seed, name, *fit.metrics(labels, p, groups)))
            counts = confusion_matrix(labels, p.argmax(axis=1), labels=CLASSES)
            for i, actual in enumerate(fit.CLASSES):
                for j, guess in enumerate(fit.CLASSES):
                    confusions.append((seed, name, actual, guess, counts[i, j]))
        np.savez_compressed(output / f"validation_{seed}.npz", y=labels, g=groups, **predictions)
    frame = pd.DataFrame(rows, columns=["crop", "model", "macro_f1", "recording_mean", "recording_q1"])
    frame.to_csv(output / "validation.csv", index=False)
    pd.DataFrame(confusions, columns=["crop", "model", "actual", "predicted", "count"]).to_csv(
        output / "confusions.csv", index=False)
    print(frame.groupby("model").agg({"macro_f1": ["mean", "min"], "recording_q1": "mean"})
          .sort_values(("macro_f1", "mean"), ascending=False).round(5).to_string(), flush=True)


def classify_samples(model, time, emg, imu, imu_new, *, device=None, activity_share=1.0):
    p = probabilities(model, input_matrices(device_views(time, emg, imu, imu_new)), 1)[0]
    if device is not None:
        _, reference = classify_device(device, time, emg, imu, imu_new)
        p = (1 - activity_share) * np.array([reference[name] for name in fit.CLASSES]) + activity_share * p
    return str(fit.CLASSES[p.argmax()]), dict(zip(fit.CLASSES.tolist(), p.tolist()))


def test_reference(name, ids):
    with np.load(HUM / "predictions" / name) as saved:
        if not np.array_equal(saved["action_id"], ids):
            raise ValueError(f"Test action order differs in {name}")
        return saved["p"]


def predict(raw, matrices, data, output, threads):
    entries = np.concatenate([batch.draw_indices(raw, seed) for seed in range(100, 106)])
    model = train(matrices, entries, raw["y"], threads)
    test = load_pair("test_windows.npz")
    ids = test[0]["ids"]
    device = test_reference("device_hum50_additive_probabilities.npz", ids)
    recording = test_reference("grid_w00_h50_probabilities.npz", ids)
    p = probabilities(model, input_matrices(test), threads)
    candidates = variants(p, device, recording)
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    for name, candidate in candidates.items():
        labels = pd.Series(fit.CLASSES[candidate.argmax(axis=1)], index=ids)
        decision = sample.assign(gesture=sample["action_id"].map(labels))
        if len(labels) != len(decision) or decision["gesture"].isna().any():
            raise ValueError("Expected one prediction for each competition action")
        decision.to_csv(output / f"aura_{name}.csv", index=False)
    np.savez_compressed(output / "probabilities.npz", action_id=ids, **candidates)
    model_file = output / "activity_live.joblib"
    joblib.dump(model, model_file, compress=3)
    model = joblib.load(model_file)
    live_device = joblib.load(HUM / "predictions" / "device_blend_live.joblib")
    expected = {name: pd.Series(fit.CLASSES[candidates[name].argmax(axis=1)], index=ids)
                for name in ("activity", "device_activity25", "device_activity50")}
    replayed = 0
    for path in sorted((RAW / "cache").glob("test_*.parquet")):
        for action, frame in pd.read_parquet(path).groupby("action_id", sort=False):
            values = (frame["t"].to_numpy(), frame[aura_io.EMG].to_numpy(),
                      frame[aura_io.IMU].to_numpy(), frame["imu_new"].to_numpy())
            _, activity_prob = classify_samples(model, *values)
            _, device_prob = classify_device(live_device, *values)
            replay = independent_variants(np.array([activity_prob[name] for name in fit.CLASSES]),
                                          np.array([device_prob[name] for name in fit.CLASSES]))
            for name, labels in expected.items():
                if fit.CLASSES[replay[name].argmax()] != labels.loc[action]:
                    raise ValueError(f"{name} gave a different prediction for action {action}")
            replayed += 1
    if replayed != len(ids):
        raise ValueError(f"Replayed {replayed} actions; expected {len(ids)}")
    print(f"Independent replay matched all {replayed} actions for {', '.join(expected)}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("window_activity"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    raw, hum = load_pair("training_windows.npz")
    matrices = input_matrices((raw, hum))
    validate(raw, matrices, args.output, threads)
    predict(raw, matrices, args.data, args.output, threads)
