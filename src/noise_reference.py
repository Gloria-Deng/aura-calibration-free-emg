"""Compare covariance-based noise suppression for recording and single-window inputs."""

import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.model_selection import GroupKFold

import batch_solution as base_sol
import aura_io
from bundle_inference import classify_samples as classify_device
import fit
import hum_experiment
from compare_current import pinch_corrected
from device_dehum import evaluate
from live_kernel import predict as device_predict
from prepare import DRAWS, build_features, save_view, standalone_features
from recording_diffusion import HUM, RAW, SEEDS, current_validation, load
from window_spectrum import device_views


DEVICE_NOISE_SHARE = 0.25
ACTIVITY_SHARE = 0.10


def quiet_covariance(frames):
    power = np.diagonal(frames, axis1=-2, axis2=-1)
    normalizer = np.maximum(np.median(power, axis=-2, keepdims=True), 1e-12)
    activity = np.sort(power / normalizer, axis=-1)[..., -3:].mean(axis=-1)
    weights = (1.0 + activity) ** -3
    noise = np.einsum("...f,...fij->...ij", weights, frames) / weights.sum(axis=-1)[..., None, None]
    scale = np.maximum(np.trace(noise, axis1=-2, axis2=-1) / noise.shape[-1], 1e-12)
    return 0.85 * noise + 0.15 * scale[..., None, None] * np.eye(noise.shape[-1])


def denoise(emg, groups=None):
    referenced = emg - np.median(emg, axis=2, keepdims=True)
    band = signal.butter(3, (18, 79), fs=emg.shape[1] / 1.4, btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(band, referenced, axis=1)
    frames = filtered.reshape(len(emg), 16, emg.shape[1] // 16, emg.shape[2])
    frame_cov = np.swapaxes(frames, -2, -1) @ frames / frames.shape[-2]
    if groups is None:
        noise = quiet_covariance(frame_cov)
    else:
        noise = np.empty(frame_cov.shape[0:1] + frame_cov.shape[-2:])
        for group in np.unique(groups):
            rows = groups == group
            blocks = frame_cov[rows].reshape(-1, emg.shape[2], emg.shape[2])
            noise[rows] = quiet_covariance(blocks)
    values, axes = np.linalg.eigh(noise)
    transposed = axes.swapaxes(-2, -1)
    root = (axes * np.sqrt(values)[..., None, :]) @ transposed
    inverse = (axes / np.sqrt(values)[..., None, :]) @ transposed
    strength, basis = np.linalg.eigh(inverse @ frame_cov.mean(axis=1) @ inverse)
    # Attenuate directions whose power is close to the low-activity estimate.
    gain = np.sqrt(np.clip(1 - 0.75 / np.maximum(strength, 0.75), 0.25, 1))
    transform = inverse @ ((basis * gain[:, None, :]) @ basis.swapaxes(-2, -1)) @ root
    result = (referenced @ transform).astype(emg.dtype)
    return result - result.mean(axis=1, keepdims=True)


def variants(current, median, noise):
    return {
        "current": current,
        "median15": 0.85 * current + 0.15 * median,
        "median30": 0.70 * current + 0.30 * median,
        "noise15": 0.85 * current + 0.15 * noise,
        "noise30": 0.70 * current + 0.30 * noise,
        "median_noise15": 0.85 * current + 0.075 * (median + noise),
    }


def report(rows, name):
    frame = pd.DataFrame(rows, columns=["crop", "model", "macro_f1", "recording_mean", "recording_q1", "pinch_f1"])
    frame.to_csv(name, index=False)
    summary = frame.groupby("model").agg(mean_macro=("macro_f1", "mean"), min_macro=("macro_f1", "min"),
                                          recording_q1=("recording_q1", "mean"), pinch_f1=("pinch_f1", "mean"))
    print(summary.sort_values("mean_macro", ascending=False).round(5).to_string(), flush=True)


def validate_device(raw, output):
    crops = [base_sol.draw_indices(raw, seed) for seed in (*DRAWS[:3], *SEEDS)]
    rows_needed = np.unique(np.concatenate(crops))
    features = standalone_features(denoise(raw["emg"][rows_needed]), raw["imu"][rows_needed])
    draws = np.stack([features[np.searchsorted(rows_needed, indices)] for indices in crops])
    labels, groups = raw["y"][crops[0]], raw["subj"][crops[0]]
    for crop in crops[1:]:
        if not (np.array_equal(raw["y"][crop], labels) and np.array_equal(raw["subj"][crop], groups)
                and np.array_equal(raw["run"][crop], raw["run"][crops[0]])):
            raise ValueError("Draws do not contain the same actions in the same order")
    scores = np.zeros((len(SEEDS), len(labels), len(fit.CLASSES)))
    for fold, (train, held) in enumerate(GroupKFold(7).split(labels, groups=groups), 1):
        source = {"S": draws[:3, train].reshape(-1, draws.shape[-1]), "y": np.tile(labels[train], 3)}
        target = {"S": draws[3:, held].reshape(-1, draws.shape[-1])}
        _, additive = device_predict(source, target)
        scores[:, held] = additive.reshape(len(SEEDS), len(held), -1)
        print(f"Single-window fold {fold}/7 completed", flush=True)
    rows = []
    for seed, probability in zip(SEEDS, scores):
        device = load(HUM / "device_dehum" / f"validation_{seed}.npz")
        if not (np.array_equal(device["y"], labels) and np.array_equal(device["g"], groups)):
            raise ValueError(f"Device comparison uses different actions for crop {seed}")
        current = device["device_hum50_additive"]
        models = {"device": current, "window_noise": probability,
                  "device_noise25": device_blend(current, probability)}
        rows.extend(evaluate(seed, labels, groups, models))
        np.savez_compressed(output / f"device_{seed}.npz", y=labels, g=groups, **models)
    report(rows, output / "device_comparison.csv")


def compare_recordings(median_root, output):
    rows = []
    for seed in SEEDS:
        noise = load(output / "hum_experiment" / f"validation_{seed}.npz")
        median = load(median_root / "hum_experiment" / f"validation_{seed}.npz")
        device = load(HUM / "device_dehum" / f"validation_{seed}.npz")
        labels, groups = noise["y"], noise["g"]
        if any(not np.array_equal(item[key], noise[key]) for item in (median, device) for key in ("y", "g")):
            raise ValueError(f"Recording comparison uses different actions for crop {seed}")
        current = pinch_corrected(current_validation(seed, labels, groups), device["device_hum50_additive"])
        rows.extend(evaluate(seed, labels, groups, variants(current, median["hum_conf50"], noise["hum_conf50"])))
    report(rows, output / "recording_comparison.csv")


def validate_recordings(data, median_root, raw, output):
    test = load(HUM / "test_windows.npz")
    views = output / "views"
    views.mkdir(exist_ok=True)
    for seed in (*DRAWS, *SEEDS):
        indices = base_sol.draw_indices(raw, seed)
        groups = raw["subj"][indices]
        emg = denoise(raw["emg"][indices], groups)
        features = build_features(emg, raw["imu"][indices], groups)
        save_view(views / f"{seed}.npz", **features, y=raw["y"][indices],
                  g=groups, run=raw["run"][indices])
        print(f"Prepared one crop per action for seed {seed}", flush=True)
    features = build_features(denoise(test["emg"], test["files"]), test["imu"], test["files"])
    save_view(views / "test.npz", **features, g=test["files"], ids=test["ids"])
    original = Path.cwd()
    try:
        os.chdir(output)
        hum_experiment.validate(data, SEEDS, folds=7, draws=3)
    finally:
        os.chdir(original)
    compare_recordings(median_root, output)


def main(data, median_root, output):
    raw = load(HUM / "training_windows.npz")
    output.mkdir(exist_ok=True)
    validate_device(raw, output)
    validate_recordings(data, median_root, raw, output)


def predict_recordings(data, median_root, output):
    original = Path.cwd()
    try:
        os.chdir(output)
        hum_experiment.predict(data, draws=len(DRAWS), write_csv=False)
    finally:
        os.chdir(original)
    current = load(Path("pinch_focus/probabilities.npz"))
    median = load(median_root / "predictions/hum_probabilities.npz")
    noise = load(output / "predictions/hum_probabilities.npz")
    ids = current["action_id"]
    if not all(np.array_equal(ids, item["action_id"]) for item in (median, noise)):
        raise ValueError("Recording model action orders differ")
    estimates = variants(current["device_pinch25"], median["hum_conf50"], noise["hum_conf50"])
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    for name, weight in (("noise15", 15), ("noise30", 30)):
        p = estimates[name]
        choices = p.argmax(axis=1)
        labels = pd.Series(fit.CLASSES[choices], index=ids)
        submission = sample.assign(gesture=sample["action_id"].map(labels))
        if submission["gesture"].isna().any() or len(labels) != len(submission):
            raise ValueError("Expected one prediction for every sample action")
        submission.to_csv(output / f"aura_noise_reference{weight}.csv", index=False)
        differences = {key: int((choices != estimates[key].argmax(axis=1)).sum())
                       for key in ("current", "median15", "median30")}
        print(f"{name}: {len(submission)} actions; differences {differences}", flush=True)
    np.savez_compressed(output / "noise_recording_probabilities.npz", action_id=ids, **estimates)


def device_blend(current, noise):
    return (1 - DEVICE_NOISE_SHARE) * current + DEVICE_NOISE_SHARE * noise


def add_activity(combined, reference, active):
    return combined + ACTIVITY_SHARE * (active - reference)


def classify_samples(model, time, emg, imu, imu_new, *, device, activity=None):
    _, filtered = device_views(time, emg, imu, imu_new)
    features = standalone_features(denoise(filtered["emg"]), filtered["imu"])
    probability = fit.device_probabilities(model, features)[0]
    _, original = classify_device(device, time, emg, imu, imu_new)
    reference = np.array([original[name] for name in fit.CLASSES])
    combined = device_blend(reference, probability)
    if activity is not None:
        from window_activity import classify_samples as classify_activity

        _, active = classify_activity(activity, time, emg, imu, imu_new)
        combined = add_activity(combined, reference, np.array([active[name] for name in fit.CLASSES]))
    return str(fit.CLASSES[combined.argmax()]), dict(zip(fit.CLASSES.tolist(), combined.tolist()))


def predict_device(data, output):
    raw = load(HUM / "training_windows.npz")
    draws = np.concatenate([base_sol.draw_indices(raw, seed) for seed in DRAWS])
    unique, inverse = np.unique(draws, return_inverse=True)
    features = standalone_features(denoise(raw["emg"][unique]), raw["imu"][unique])
    print(f"Fitting independent model on {len(draws)} training crops", flush=True)
    training = {"S": features[inverse], "y": raw["y"][draws]}
    del raw, features
    model = fit.fit_device(training, additive=True)
    del training
    output.mkdir(exist_ok=True)
    model_path = output / "noise_live.joblib"
    joblib.dump(model, model_path, compress=3)
    model = joblib.load(model_path)

    test = load(HUM / "test_windows.npz")
    reference = load(HUM / "predictions" / "device_hum50_additive_probabilities.npz")
    ids = test["ids"]
    if not np.array_equal(ids, reference["action_id"]):
        raise ValueError("Test action order differs from the existing independent model")
    target = standalone_features(denoise(test["emg"]), test["imu"])
    p = device_blend(reference["p"], fit.device_probabilities(model, target))
    write_device_submission(data, output, model, ids, p, "device_noise25", reference["p"])


def predict_activity(data, output, activity_results):
    combined = load(output / "device_noise25_probabilities.npz")
    reference = load(HUM / "predictions" / "device_hum50_additive_probabilities.npz")
    active = load(activity_results / "probabilities.npz")
    ids = combined["action_id"]
    if not all(np.array_equal(ids, value["action_id"]) for value in (reference, active)):
        raise ValueError("Independent model action orders differ")
    noise_model = joblib.load(output / "noise_live.joblib")
    activity_model = joblib.load(activity_results / "activity_live.joblib")
    p = add_activity(combined["p"], reference["p"], active["activity"])
    write_device_submission(data, output, noise_model, ids, p, "device_noise25_activity10",
                            combined["p"], activity=activity_model)


def write_device_submission(data, output, model, ids, p, name, previous, *, activity=None):
    expected = pd.Series(fit.CLASSES[p.argmax(axis=1)], index=ids)
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    submission = sample.assign(gesture=sample["action_id"].map(expected))
    if submission["gesture"].isna().any() or len(expected) != len(submission):
        raise ValueError("Expected one prediction for every sample action")

    device = joblib.load(HUM / "predictions" / "device_blend_live.joblib")
    replayed = set()
    for path in sorted((RAW / "cache").glob("test_*.parquet")):
        for action, frame in pd.read_parquet(path).groupby("action_id", sort=False):
            values = (frame["t"].to_numpy(), frame[aura_io.EMG].to_numpy(),
                      frame[aura_io.IMU].to_numpy(), frame["imu_new"].to_numpy())
            gesture, _ = classify_samples(model, *values, device=device, activity=activity)
            if gesture != expected.loc[action]:
                raise ValueError(f"Single-window replay differs for action {action}")
            replayed.add(action)
    if replayed != set(ids):
        raise ValueError(f"Replayed {len(replayed)} distinct actions; expected {len(ids)}")
    submission.to_csv(output / f"aura_{name}.csv", index=False)
    np.savez_compressed(output / f"{name}_probabilities.npz", action_id=ids, p=p)
    changes = (p.argmax(axis=1) != previous.argmax(axis=1)).sum()
    print(f"{name}: single-window replay matched all {len(replayed)} actions; "
          f"{changes} changed versus the comparison model", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--median-results", type=Path, default=Path("median_reference"))
    parser.add_argument("--activity-results", type=Path, default=Path("window_activity"))
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--predict-device", action="store_true")
    stage.add_argument("--combine-activity", action="store_true")
    stage.add_argument("--predict-recording", action="store_true")
    args = parser.parse_args()
    if args.predict_device:
        predict_device(args.data.resolve(), args.output.resolve())
    elif args.combine_activity:
        predict_activity(args.data.resolve(), args.output.resolve(), args.activity_results.resolve())
    elif args.predict_recording:
        predict_recordings(args.data.resolve(), args.median_results.resolve(), args.output.resolve())
    else:
        main(args.data.resolve(), args.median_results.resolve(), args.output.resolve())
