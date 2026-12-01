"""Generate independent-window raw/de-hum device-kernel blends on WHU."""

import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import fit


RAW_ROOT = Path(os.environ.get("AURA_RAW_ROOT", "outputs/nov23"))


def main(data):
    target = dict(np.load(RAW_ROOT / "views" / "test.npz"))
    model = joblib.load(RAW_ROOT / "predictions" / "device_additive.joblib")
    raw = fit.device_probabilities(model, target["S"])
    with np.load("predictions/hum_device_probabilities.npz") as saved:
        if not np.array_equal(saved["action_id"], target["ids"]):
            raise ValueError("Raw/de-hum device action order differs")
        hum = saved["hum_additive"]
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    output = Path("predictions")
    for weight in (0.25, 0.50, 0.75):
        probability = (1 - weight) * raw + weight * hum
        name = f"device_hum{int(weight*100)}_additive"
        labels = pd.Series(fit.CLASSES[probability.argmax(axis=1)], index=target["ids"])
        submission = sample.assign(gesture=sample["action_id"].map(labels))
        if len(labels) != len(submission) or submission["gesture"].isna().any():
            raise ValueError("Expected one prediction for every sample action")
        submission.to_csv(output / f"{name}.csv", index=False)
        np.savez_compressed(output / f"{name}_probabilities.npz", p=probability,
                            action_id=target["ids"])
        print(f"{name}: {len(submission)} actions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    main(parser.parse_args().data)
