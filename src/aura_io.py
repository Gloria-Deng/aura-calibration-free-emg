"""Clean dataset I/O, column definitions, and fixed-grid window resampling for Aura EMG/IMU."""

from pathlib import Path
import numpy as np
import pandas as pd

CLASSES = ("rest", "fist", "open", "point", "pinch", "thumb-up")
EMG = [f"ch{i}" for i in range(1, 9)]
IMU = ["ax", "ay", "az", "gx", "gy", "gz"]
DURATION = 1.4


def resample_rows(values: np.ndarray, n_samples: int = 256) -> np.ndarray:
    """Linearly interpolate a (T, C) window along time to a fixed length."""
    arr = np.asarray(values, dtype=np.float32)
    t_len = arr.shape[0]
    if t_len == n_samples:
        return arr.copy()
    if t_len <= 1:
        return np.repeat(arr[:1], n_samples, axis=0)
    src = np.arange(t_len, dtype=np.float64)
    grid = np.linspace(0.0, t_len - 1.0, n_samples)
    cols = [np.interp(grid, src, arr[:, c]) for c in range(arr.shape[1])]
    return np.column_stack(cols).astype(np.float32)


def centre(values: np.ndarray) -> np.ndarray:
    """Subtract the per-channel mean independently within one window."""
    arr = np.asarray(values, dtype=np.float32)
    return arr - np.mean(arr, axis=0, keepdims=True)


def emg_from_block(block: pd.DataFrame) -> np.ndarray:
    """Extract and resample 8-channel EMG samples from a recording slice."""
    return resample_rows(block[EMG].to_numpy(dtype=np.float32), 256)


def imu_from_block(block: pd.DataFrame) -> np.ndarray:
    """Extract freshly updated 6-axis IMU samples interpolated uniformly to 64 steps."""
    t = block["t"].to_numpy(dtype=np.float64)
    imu = block[IMU].to_numpy(dtype=np.float32)
    fresh = block["imu_new"].to_numpy() == 1
    if fresh.sum() >= 6:
        t, imu = t[fresh], imu[fresh]
    if len(t) <= 1 or t[-1] <= t[0]:
        t = (t[0] if len(t) else 0.0) + np.arange(len(imu), dtype=np.float64) * 0.001
    grid = np.linspace(t[0], t[-1], 64)
    cols = [np.interp(grid, t, imu[:, c]) for c in range(imu.shape[1])]
    return np.column_stack(cols).astype(np.float32)


def prepare(data: Path) -> tuple[Path, Path]:
    """Assemble centered 1.4 s training and test window archives from cached parquet logs."""
    cache = Path("cache")
    train_emg, train_imu, train_y, train_subj, train_run = [], [], [], [], []
    class_to_id = {c: i for i, c in enumerate(CLASSES)}

    for path in sorted(cache.glob("train_*.parquet")):
        subj = int(path.stem.split("_")[1])
        df = pd.read_parquet(path)
        boundary = df["label"].ne(df["label"].shift()) | df["label_source"].ne(df["label_source"].shift())
        for run_id, block in df.groupby(boundary.cumsum(), sort=False):
            label = block["label"].iloc[0]
            if block["label_source"].iloc[0] != "guided" or label not in class_to_id:
                continue
            t = block["t"].to_numpy(dtype=np.float64)
            span = t[-1] - t[0]
            if span < 1.38:
                continue
            mid = 0.5 * (t[0] + t[-1])
            win = block.loc[(t >= mid - DURATION / 2) & (t <= mid + DURATION / 2)]
            if len(win) < 40:
                continue
            train_emg.append(centre(emg_from_block(win)))
            train_imu.append(centre(imu_from_block(win)))
            train_y.append(class_to_id[label])
            train_subj.append(subj)
            train_run.append(int(run_id))

    train_out = Path("training_windows.npz")
    np.savez_compressed(
        train_out,
        emg=np.stack(train_emg),
        imu=np.stack(train_imu),
        y=np.asarray(train_y, dtype=np.int64),
        subj=np.asarray(train_subj, dtype=np.int64),
        run=np.asarray(train_run, dtype=np.int64),
    )

    test_emg, test_imu, test_files, test_ids = [], [], [], []
    for file_idx, path in enumerate(sorted(cache.glob("test_*.parquet"))):
        df = pd.read_parquet(path)
        for action_id, block in df.groupby("action_id", sort=False):
            test_emg.append(centre(emg_from_block(block)))
            test_imu.append(centre(imu_from_block(block)))
            test_files.append(file_idx)
            test_ids.append(action_id)

    test_out = Path("test_windows.npz")
    np.savez_compressed(
        test_out,
        emg=np.stack(test_emg),
        imu=np.stack(test_imu),
        files=np.asarray(test_files, dtype=np.int64),
        ids=np.asarray(test_ids),
    )
    return train_out, test_out
