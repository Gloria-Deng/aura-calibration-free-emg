"""Construct fixed time grids for both sensors before computing window features."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aura_io import CLASSES, EMG, IMU
from prepare import save_view, write_views


DURATION = 1.4


def center_samples(times, samples, midpoint, count):
    times, indices = np.unique(times, return_index=True)
    grid = midpoint + ((np.arange(count) + 0.5) / count - 0.5) * DURATION
    result = np.column_stack([np.interp(grid, times, channel)
                              for channel in samples[indices].T]).astype("float32")
    return result - result.mean(axis=0)


def resample(frame, midpoint):
    timestamp = frame["t"].to_numpy(dtype="float64")
    emg = center_samples(timestamp, frame[EMG].to_numpy(), midpoint, 256)
    fresh = frame["imu_new"].to_numpy() == 1
    source = frame.loc[fresh] if fresh.sum() >= 6 else frame
    imu = center_samples(source["t"].to_numpy(dtype="float64"),
                         source[IMU].to_numpy(), midpoint, 64)
    return emg, imu


def training_windows(cache):
    emg, imu, labels, subjects, runs = [], [], [], [], []
    for path in sorted(cache.glob("train_*.parquet")):
        recording = int(path.stem.split("_")[1])
        frame = pd.read_parquet(path)
        boundary = frame["label"].ne(frame["label"].shift()) | frame["label_source"].ne(
            frame["label_source"].shift())
        for run, block in frame.groupby(boundary.cumsum(), sort=False):
            label = block["label"].iloc[0]
            if block["label_source"].iloc[0] != "guided" or label not in CLASSES:
                continue
            time = block["t"].to_numpy(dtype="float64")
            span = time[-1] - time[0]
            if span < 1.38:
                continue
            last = max(0, span - DURATION)
            offsets = (np.array([last / 2]) if span < 1.6 else
                       np.linspace(0, last, max(1, int((span - DURATION) / 0.35) + 2)))
            for offset in offsets:
                start = time[0] + offset
                window = block[(time >= start) & (time < start + DURATION)]
                observed = window["t"]
                if len(window) < 40 or observed.max() - observed.min() < 1.3:
                    continue
                e, i = resample(window, start + DURATION / 2)
                emg.append(e)
                imu.append(i)
                labels.append(CLASSES.index(label))
                subjects.append(recording)
                runs.append(run)
    return dict(emg=np.stack(emg), imu=np.stack(imu), y=np.asarray(labels),
                subj=np.asarray(subjects), run=np.asarray(runs))


def testing_windows(cache):
    emg, imu, files, ids = [], [], [], []
    for path in sorted(cache.glob("test_*.parquet")):
        frame = pd.read_parquet(path)
        for action, block in frame.groupby("action_id", sort=True):
            time = block["t"]
            e, i = resample(block, 0.5 * (time.min() + time.max()))
            emg.append(e)
            imu.append(i)
            files.append(path.stem)
            ids.append(action)
    return dict(emg=np.stack(emg), imu=np.stack(imu), files=np.asarray(files), ids=np.asarray(ids))


def main(cache):
    parts = [("training_windows.npz", training_windows), ("test_windows.npz", testing_windows)]
    for name, build in parts:
        path = Path(name)
        if not path.exists():
            save_view(path, **build(cache))
    with np.load(parts[0][0]) as train, np.load(parts[1][0]) as test:
        print(f"{len(train['y'])} train windows, {len(test['ids'])} test actions", flush=True)
        write_views(dict(train), dict(test), Path("views"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    main(parser.parse_args().cache)
