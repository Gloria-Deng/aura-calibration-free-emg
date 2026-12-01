"""Package and verify a strictly window-local de-hummed Aura device model."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import aura_io
import fit
from dehum import dehum


def classify_samples(model, time, emg, imu, imu_new):
    """Classify one raw action window; no other action or session enters."""
    time = np.asarray(time, dtype=np.float64)
    raw_emg = np.asarray(emg, dtype=np.float64)
    emg256 = aura_io.resample_rows(dehum(raw_emg), 256)
    imu = np.asarray(imu, dtype=np.float32)
    fresh = np.asarray(imu_new) == 1
    if fresh.sum() >= 6:
        time, imu = time[fresh], imu[fresh]
    if time[-1] <= time[0]:
        time = time[0] + np.arange(len(time)) * 0.001
    grid = np.linspace(time[0], time[-1], 64)
    imu64 = np.column_stack([np.interp(grid, time, channel) for channel in imu.T]).astype(np.float32)
    return fit.classify_window(model, emg256, imu64)


def main(data):
    model = fit.fit_device(fit.training_views(6), additive=True)
    target = fit.load_view("test")
    probability = fit.device_probabilities(model, target["S"])
    labels = pd.Series(fit.CLASSES[probability.argmax(axis=1)], index=target["ids"])
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    submission = sample.assign(gesture=sample["action_id"].map(labels))
    if len(labels) != len(submission) or submission["gesture"].isna().any():
        raise ValueError("Expected one prediction for every sample action")
    checked = 0
    for path in sorted(Path("cache").glob("test_*.parquet")):
        for action, block in pd.read_parquet(path).groupby("action_id", sort=False):
            gesture, _ = classify_samples(model, block["t"], block[aura_io.EMG],
                                          block[aura_io.IMU], block["imu_new"])
            if gesture != labels.loc[action]:
                raise ValueError(f"Independent de-hum inference differs for action {action}")
            checked += 1
    if checked != len(submission):
        raise ValueError(f"Checked {checked} actions instead of {len(submission)}")
    output = Path("predictions")
    output.mkdir(exist_ok=True)
    joblib.dump(model, output / "dehum_device_additive.joblib", compress=3)
    submission.to_csv(output / "dehum_device_additive.csv", index=False)
    metadata = {
        "model": "dehum_device_additive",
        "classes": fit.CLASSES.tolist(),
        "window_seconds": 1.4,
        "independent_windows": True,
        "session_adaptation": False,
        "dehum_sha256": hashlib.sha256(Path("dehum.py").read_bytes()).hexdigest(),
        "verified_actions": checked,
        "submission_sha256": hashlib.sha256((output / "dehum_device_additive.csv").read_bytes()).hexdigest(),
    }
    (output / "dehum_device_additive.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Independent de-hum inference reproduced {checked} choices", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    main(parser.parse_args().data)
