"""Compare recording-local averaging based on mutual signal similarity."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import f1_score

import batch_solution as csp
import fit


RESULTS = Path("local_consensus")
PINCH = int(np.flatnonzero(fit.CLASSES == "pinch")[0])


def mutual_signal_average(probability, view, amount):
    groups = view["g"]
    standalone = csp.ranknorm(view["S"], groups)
    output = probability.copy()
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        if len(rows) < 3:
            continue
        distance = np.zeros((len(rows), len(rows)))
        for features, weight in ((view["R"], 0.35), (view["M"], 0.35), (standalone, 0.30)):
            block = features[rows]
            distance += weight * cdist(block, block, "sqeuclidean") / block.shape[1]
        np.fill_diagonal(distance, np.inf)
        nearest = np.argsort(distance, axis=1)[:, :min(3, len(rows)-1)]
        edges = np.zeros_like(distance, dtype=bool)
        edges[np.arange(len(rows))[:, None], nearest] = True
        mutual = edges & edges.T
        local = np.take_along_axis(distance, nearest, axis=1)[:, -1]
        scale = np.sqrt(local[:, None] * local[None, :]).clip(min=1e-8)
        weights = np.exp(-2 * distance / scale) * mutual
        mass = weights.sum(axis=1)
        connected = mass > 0
        estimate = (weights[connected] @ probability[rows]) / mass[connected, None]
        output[rows[connected]] = (1 - amount) * probability[rows[connected]] + amount * estimate
    return output


def variants(base, view, base_pred):
    mixed = 0.60*base + 0.40*base_cov
    return dict(all_signals=base, consensus_signal=mutual_signal_average(base, view, 0.30),
                consensus_confidence=fit.neighbor_average(base, view, 0.30),
                base_signal=mutual_signal_average(base_pred, view, 0.30),
                mixed_signal=mutual_signal_average(mixed, view, 0.30))


def validate():
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for seed in (777, 888, 5151):
        view = fit.load_view(seed)
        with np.load(f"validation_3draws_{seed}.npz") as source:
            if not (np.array_equal(source["y"], view["y"]) and np.array_equal(source["g"], view["g"])):
                raise ValueError(f"Different held-out recordings for crop {seed}")
            prediction = variants(source["all_signals"], view, source["base_cov"])
        for name, p in prediction.items():
            score = fit.metrics(view["y"], p, view["g"])
            pinch = f1_score(view["y"] == PINCH, p.argmax(1) == PINCH)
            rows.append((seed, name, *score, pinch))
            print(f"{seed} {name}: overall {score[0]:.5f} pinch {pinch:.5f}", flush=True)
        np.savez_compressed(RESULTS / f"validation_{seed}.npz", **prediction, y=view["y"], g=view["g"])
    pd.DataFrame(rows, columns=["crop_seed", "model", "macro_f1", "file_mean", "file_q1", "pinch_f1"]
                 ).to_csv(RESULTS / "validation.csv", index=False)


def predict(data, method):
    target = fit.load_view("test")
    with np.load("predictions/probabilities.npz") as source:
        if not np.array_equal(source["action_id"], target["ids"]):
            raise ValueError("Action order differs from the submitted ensemble")
        base, base_cov = source["all_signals"], source["base_cov"]
    p = variants(base, target, base_pred)[method]
    labels = pd.Series(fit.CLASSES[p.argmax(axis=1)], index=target["ids"])
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["action_id"])
    submission = sample.assign(gesture=sample["action_id"].map(labels))
    if len(labels) != len(submission) or submission["gesture"].isna().any():
        raise ValueError("Expected one prediction for each competition action")
    submission.to_csv(Path("predictions") / f"{method}.csv", index=False)
    np.savez_compressed(Path("predictions") / f"{method}_probabilities.npz",
                        p=p, action_id=target["ids"])
    changed = np.count_nonzero(p.argmax(axis=1) != base.argmax(axis=1))
    print(f"{method}: {len(submission)} actions, {changed} choices changed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("validate", "predict"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--method", choices=("consensus_signal", "consensus_confidence",
                                              "base_signal", "mixed_signal"),
                        default="consensus_signal")
    args = parser.parse_args()
    if args.stage == "validate":
        validate()
    else:
        predict(args.data, args.method)
