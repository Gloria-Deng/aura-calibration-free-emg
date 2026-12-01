"""Replay all Aura test actions through the exported single-window bundle API."""

import argparse
import math
from pathlib import Path

import joblib
import pandas as pd

import aura_io
from bundle_inference import classify_samples


def main(data):
    bundle = joblib.load("predictions/device_blend_live.joblib")
    expected = pd.read_csv("predictions/device_blend_live.csv").set_index("action_id")["gesture"]
    checked = 0
    for path in sorted(Path("cache").glob("test_*.parquet")):
        for action, block in pd.read_parquet(path).groupby("action_id", sort=False):
            gesture, probability = classify_samples(
                bundle, block["t"], block[aura_io.EMG], block[aura_io.IMU], block["imu_new"])
            if gesture != expected.loc[action]:
                raise ValueError(f"Bundle API differs for action {action}")
            if not all(math.isfinite(value) for value in probability.values()):
                raise ValueError(f"Non-finite probability for action {action}")
            checked += 1
    if checked != len(expected):
        raise ValueError(f"Checked {checked} actions instead of {len(expected)}")
    print(f"BUNDLE_API_REPLAY_OK actions={checked}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    main(parser.parse_args().data)
