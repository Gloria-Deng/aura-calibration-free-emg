"""Prepare batch and independently usable window features from v2 XLSX files."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

import aura_io
import batch_solution as batch
import prepare_clean


DRAWS = (100, 101, 102, 103, 104, 105)
VALIDATION = (777, 888, 5151)
UPPER = np.triu_indices(8)


def prepare_recordings(data):
    cache = Path("cache")
    cache.mkdir(exist_ok=True)
    for split in ("train", "test"):
        for source in sorted((data / split).glob("*.xlsx")):
            target = cache / (source.stem + ".parquet")
            if target.exists():
                continue
            columns = ["t", "imu_new", *aura_io.EMG, *aura_io.IMU]
            columns.extend(["label", "label_source"] if split == "train" else ["action_id"])
            frame = pd.read_excel(source, usecols=columns, engine="calamine")
            temp = target.with_suffix(".tmp")
            frame.to_parquet(temp, index=False)
            temp.replace(target)
    # The published reader restores action IDs and centers EMG and IMU per window.
    aura_io.prepare(data)


def amplitude_shape(x):
    power = np.maximum(np.mean(x**2, axis=1), 1e-12)
    level = np.log(power)
    return np.column_stack((level - level.mean(axis=1, keepdims=True),
                            np.sort(level, axis=1) - level.mean(axis=1, keepdims=True)))


def covariance_shape(x):
    centered = x - x.mean(axis=1, keepdims=True)
    cov = centered.transpose(0, 2, 1) @ centered / x.shape[1]
    scale = np.maximum(np.trace(cov, axis1=1, axis2=2), 1e-12)
    cov = cov / scale[:, None, None] + 0.002 * np.eye(8)
    values, vectors = np.linalg.eigh(cov)
    log_cov = (vectors * np.log(values)[:, None, :]) @ vectors.transpose(0, 2, 1)
    return log_cov[:, UPPER[0], UPPER[1]]


def standalone_features(emg, imu):
    """Use one window at a time, with relative EMG quantities and centered IMU."""
    features = []
    band_power = []
    # Interpolation produces 256 samples per 1.4-second EMG window.
    fs = 256 / 1.4
    for low, high in ((12, 82), (18, 43), (48, 81)):
        sos = signal.butter(3, (low, high), fs=fs, btype="bandpass", output="sos")
        filtered = signal.sosfiltfilt(sos, emg, axis=1)
        band_power.append(np.maximum(np.mean(filtered**2, axis=1), 1e-12))
        features.extend((amplitude_shape(filtered), covariance_shape(filtered)))
        for part in np.array_split(filtered, 3, axis=1):
            features.append(covariance_shape(part))
        density = np.mean(filtered**2, axis=(1, 2), keepdims=True)
        envelope = np.abs(filtered) / np.sqrt(np.maximum(density, 1e-12))
        envelope = signal.sosfiltfilt(signal.butter(2, 7, fs=fs, output="sos"), envelope, axis=1)
        features.append(covariance_shape(envelope))
        total = np.maximum(np.sum(filtered**2, axis=(1, 2)), 1e-12)
        for part in np.array_split(filtered, 4, axis=1):
            features.append(np.sum(part**2, axis=1) / total[:, None])
    low, high = band_power[1:]
    features.append(np.log(low) - np.log(high))
    features.append((np.log(low.sum(axis=1)) - np.log(high.sum(axis=1)))[:, None])
    for channels in (imu[:, :, :3], imu[:, :, 3:]):
        magnitude = np.linalg.norm(channels, axis=2)
        accel = np.linalg.norm(np.diff(channels, axis=1), axis=2)
        values = [np.mean(magnitude, axis=1), np.std(magnitude, axis=1),
                  np.quantile(magnitude, 0.9, axis=1), np.mean(accel, axis=1)]
        features.append(np.log1p(np.column_stack(values)))
        features.append(np.log1p(np.std(channels, axis=1)))
        features.append(np.log1p(np.mean(np.abs(np.diff(channels, axis=1)), axis=1)))
        excursion = np.cumsum(channels, axis=1) * (1.4 / channels.shape[1])
        features.append(np.log1p(np.max(np.linalg.norm(excursion, axis=2), axis=1))[:, None])
        scatter = channels.transpose(0, 2, 1) @ channels
        eig = np.linalg.eigvalsh(scatter).clip(min=0)
        features.append(eig / np.maximum(eig.sum(axis=1, keepdims=True), 1e-12))
    return np.column_stack(features).astype("float32")


def build_features(emg, imu, groups):
    return dict(**batch.features(emg, imu, groups, "ch"), S=standalone_features(emg, imu))


def save_view(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def write_views(train, test, out):
    out.mkdir(exist_ok=True)
    for seed in (*DRAWS, *VALIDATION):
        path = out / f"{seed}.npz"
        if path.exists():
            continue
        ix = batch.draw_indices(train, seed)
        groups = train["subj"][ix]
        prepared = build_features(train["emg"][ix], train["imu"][ix], groups)
        save_view(path, **prepared, y=train["y"][ix], g=groups, run=train["run"][ix])
        print(f"prepared {seed} with {len(ix)} windows", flush=True)
    path = out / "test.npz"
    if not path.exists():
        groups = test["files"]
        prepared = build_features(test["emg"], test["imu"], groups)
        save_view(path, **prepared, g=groups, ids=test["ids"])
    print("prepared all views", flush=True)


def main(data):
    prepare_recordings(data)
    cache = Path("training_windows.npz")
    if not cache.exists():
        save_view(cache, **prepare_clean.build())
    with np.load(cache) as train, np.load("test_windows.npz") as test:
        write_views(dict(train), dict(test), Path("views"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    main(parser.parse_args().data)
