"""Package and verify the independent raw/de-hum device blend for live use."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import aura_io
import fit
from dehum_live import classify_samples as classify_dehum_samples


RAW_ROOT = Path(os.environ.get("AURA_RAW_ROOT", "outputs/nov23"))


def main(data):
    raw_model = joblib.load(RAW_ROOT / "predictions" / "device_additive.joblib")
    hum_model = joblib.load("predictions/dehum_device_additive.joblib")
    raw_view = dict(np.load(RAW_ROOT / "views" / "test.npz"))
    hum_view = dict(np.load("views/test.npz"))
    if not np.array_equal(raw_view["ids"], hum_view["ids"]):
        raise ValueError("Raw/de-hum action order differs")
    raw = fit.device_probabilities(raw_model, raw_view["S"])
    hum = fit.device_probabilities(hum_model, hum_view["S"])
    probability = 0.5 * (raw + hum)
    labels = pd.Series(fit.CLASSES[probability.argmax(axis=1)], index=raw_view["ids"])
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    submission = sample.assign(gesture=sample["action_id"].map(labels))
    if len(labels) != len(submission) or submission["gesture"].isna().any():
        raise ValueError("Expected one prediction for every sample action")
    checked = 0
    for path in sorted(Path("cache").glob("test_*.parquet")):
        for action, block in pd.read_parquet(path).groupby("action_id", sort=False):
            _, raw_probability = fit.classify_samples(
                raw_model, block["t"], block[aura_io.EMG], block[aura_io.IMU], block["imu_new"])
            _, hum_probability = classify_dehum_samples(
                hum_model, block["t"], block[aura_io.EMG], block[aura_io.IMU], block["imu_new"])
            combined = np.array([0.5 * (raw_probability[name] + hum_probability[name])
                                 for name in fit.CLASSES])
            gesture = str(fit.CLASSES[np.argmax(combined)])
            if gesture != labels.loc[action]:
                raise ValueError(f"Independent blend inference differs for action {action}")
            checked += 1
    if checked != len(submission):
        raise ValueError(f"Checked {checked} actions instead of {len(submission)}")
    output = Path("predictions")
    bundle = {"raw": raw_model, "hum": hum_model, "raw_weight": 0.5, "hum_weight": 0.5,
              "classes": fit.CLASSES.tolist()}
    joblib.dump(bundle, output / "device_blend_live.joblib", compress=3)
    submission.to_csv(output / "device_blend_live.csv", index=False)
    reference = output / "device_hum50_additive.csv"
    digest = hashlib.sha256((output / "device_blend_live.csv").read_bytes()).hexdigest()
    reference_digest = hashlib.sha256(reference.read_bytes()).hexdigest()
    if digest != reference_digest:
        raise ValueError("Live bundle output differs from the submitted blend candidate")
    metadata = {
        "model": "device_blend_live",
        "classes": fit.CLASSES.tolist(),
        "window_seconds": 1.4,
        "independent_windows": True,
        "session_adaptation": False,
        "raw_weight": 0.5,
        "hum_weight": 0.5,
        "verified_actions": checked,
        "submission_sha256": digest,
        "matches_device_hum50_additive": True,
    }
    (output / "device_blend_live.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Independent raw/de-hum blend reproduced {checked} choices; sha256={digest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    main(parser.parse_args().data)
