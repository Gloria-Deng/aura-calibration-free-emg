"""Train the existing covariance classifier with a median electrode reference."""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

import compare_current
import hum_experiment
from prepare import write_views
from recording_diffusion import HUM, SEEDS, load


COMPARED_MODELS = ("hum_conf50", "raw_hum50_conf50", "raw_hum50_mutual30")


def emphasize_contractions(emg):
    frames = 16
    samples = emg.shape[1] // frames
    band = signal.butter(3, (18, 79), fs=emg.shape[1] / 1.4, btype="bandpass", output="sos")
    for start in range(0, len(emg), 256):
        window = emg[start:start + 256]
        filtered = signal.sosfiltfilt(band, window, axis=1)
        power = (filtered.reshape(len(window), frames, samples, 8) ** 2).mean(axis=2)
        channel_level = np.median(power, axis=1, keepdims=True)
        floor = np.maximum(0.1 * channel_level.mean(axis=2, keepdims=True), 1e-12)
        relative = power / (channel_level + floor)
        local_activity = np.sqrt(np.sort(relative, axis=2)[:, :, -2:].mean(axis=2))
        frame_weights = np.clip(local_activity, 0.65, 1.75)
        weights = uniform_filter1d(np.repeat(frame_weights, samples, axis=1), samples, axis=1)
        weights /= weights.mean(axis=1, keepdims=True)
        weights = weights[:, :, None]
        window -= (weights * window).mean(axis=1, keepdims=True)
        window *= np.sqrt(weights)


def referenced_windows(path, weight_contractions=False):
    windows = load(path)
    emg = windows["emg"]
    # A voltage shared across electrodes at a sample is removed independently
    # from each window. Restore the zero temporal mean expected by the features.
    local = emg - np.median(emg, axis=2, keepdims=True)
    if weight_contractions:
        emphasize_contractions(local)
    local -= local.mean(axis=1, keepdims=True)
    windows["emg"] = local
    return windows


def run(data, output, predict_only, blend_only, *, validate_only=False, weight_contractions=False):
    original = Path.cwd()
    output = output.resolve()
    output.mkdir(exist_ok=True)
    if not (predict_only or blend_only):
        prepared = HUM.resolve()
        train = referenced_windows(prepared / "training_windows.npz", weight_contractions)
        test = referenced_windows(prepared / "test_windows.npz", weight_contractions)
        write_views(train, test, output / "views")
        del train, test
        try:
            os.chdir(output)
            hum_experiment.validate(data, SEEDS, folds=7, draws=3)
        finally:
            os.chdir(original)

    model = output / "hum_experiment"
    if not blend_only:
        for key in COMPARED_MODELS:
            comparison = output / f"compare_{key}"
            comparison.mkdir(exist_ok=True)
            print(f"Current model compared with {key}", flush=True)
            compare_current.validate(model, key, comparison)

        if validate_only:
            return
        try:
            os.chdir(output)
            hum_experiment.predict(data, draws=6, write_csv=False)
        finally:
            os.chdir(original)
    probability_file = output / "predictions" / "hum_probabilities.npz"
    for key in COMPARED_MODELS:
        comparison = output / f"compare_{key}"
        comparison.mkdir(exist_ok=True)
        print(f"Writing comparisons for {key}", flush=True)
        compare_current.predict(data, probability_file, key, comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weight-contractions", action="store_true",
                        help="Weight active portions of each window before covariance estimation")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--validate-only", action="store_true",
                       help="Compare held-out recordings without fitting the full test predictor")
    stage.add_argument("--predict-only", action="store_true",
                       help="Reuse completed validation and prepared views")
    stage.add_argument("--blend-only", action="store_true",
                       help="Reuse completed test probabilities")
    args = parser.parse_args()
    default_output = "contraction_reference" if args.weight_contractions else "median_reference"
    run(args.data.resolve(), args.output or Path(default_output), args.predict_only, args.blend_only,
        validate_only=args.validate_only, weight_contractions=args.weight_contractions)
