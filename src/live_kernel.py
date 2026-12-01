"""Compare single-window models with separate EMG and IMU similarities."""

import argparse
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import fit
from aura_io import EMG, IMU
from recording_metric import joint_targets


SEEDS = (777, 888, 5151)
RESULTS = Path("live_kernel")
PINCH = int(np.flatnonzero(fit.CLASSES == "pinch")[0])


def predict(source, target):
    scaler = StandardScaler().fit(source["S"])
    x = np.clip(scaler.transform(source["S"]), -6, 6)
    t = np.clip(scaler.transform(target["S"]), -6, 6)
    d, cross = fit.device_modal_distances(x, x), fit.device_modal_distances(t, x)
    y = np.eye(len(fit.CLASSES))[source["y"]]
    p = np.zeros((2, len(t), len(fit.CLASSES)))
    for gamma, ridge in ((0.5, 0.15), (1.0, 0.07)):
        for i, (k, kt) in enumerate(zip(fit.device_modal_kernels(d, gamma),
                                        fit.device_modal_kernels(cross, gamma))):
            coef = fit.solve_kernel(k, y, ridge)
            p[i] += softmax(5 * (kt @ coef), axis=1)/2
    return p


def validate():
    source = fit.training_views(3)
    views = [fit.load_view(seed) for seed in SEEDS]
    y, groups = views[0]["y"], views[0]["g"]
    for view in views[1:]:
        if not all(np.array_equal(view[name], views[0][name]) for name in ("y", "g", "run")):
            raise ValueError("Different actions in the held-out crops")
    p = np.empty((2, len(SEEDS), len(y), len(fit.CLASSES)))
    for fold, (_, ix) in enumerate(GroupKFold(7).split(y, groups=groups), 1):
        start = time.monotonic()
        training = fit.take_rows(source, ~np.isin(source["g"], groups[ix]))
        test = joint_targets(views, ix)
        p[:, :, ix] = predict(training, test).reshape(2, len(SEEDS), len(ix), -1)
        print(f"fold {fold} completed in {time.monotonic()-start:.1f}s", flush=True)
    rows = []
    for i, seed in enumerate(SEEDS):
        base, additive = p[:, i]
        models = dict(device_imu=base, device_additive=additive, device_mix=0.5*(base+additive))
        for name, probability in models.items():
            score = fit.metrics(y, probability, groups)
            pinch = f1_score(y == PINCH, probability.argmax(1) == PINCH)
            rows.append((seed, name, *score, pinch))
            print(f"{seed} {name}: overall {score[0]:.5f} pinch {pinch:.5f}", flush=True)
        np.savez_compressed(RESULTS / f"validation_{seed}.npz", **models, y=y, g=groups)
    pd.DataFrame(rows, columns=["crop_seed", "model", "macro_f1", "file_mean", "file_q1", "pinch_f1"]
                 ).to_csv(RESULTS / "validation.csv", index=False)


def write_model(data):
    model = fit.fit_device(fit.training_views(6), additive=True)
    target = fit.load_view("test")
    probability = fit.device_probabilities(model, target["S"])
    labels = pd.Series(fit.CLASSES[probability.argmax(1)], index=target["ids"])
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    submission = sample.assign(gesture=sample["action_id"].map(labels))
    if len(labels) != len(submission) or submission["gesture"].isna().any():
        raise ValueError("Expected one prediction for each competition action")
    checked = 0
    for path in sorted(Path("cache").glob("test_*.parquet")):
        for action, block in pd.read_parquet(path).groupby("action_id", sort=False):
            gesture, _ = fit.classify_samples(model, block["t"], block[EMG], block[IMU], block["imu_new"])
            if gesture != labels.loc[action]:
                raise ValueError(f"Independent inference differs for action {action}")
            checked += 1
    if checked != len(submission):
        raise ValueError(f"Checked {checked} actions instead of {len(submission)}")
    joblib.dump(model, "predictions/device_additive.joblib", compress=3)
    submission.to_csv("predictions/device_additive.csv", index=False)
    print(f"Independent raw-window inference reproduced {checked} choices", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict-data", type=Path)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.predict_data:
        write_model(args.predict_data)
    else:
        validate()
