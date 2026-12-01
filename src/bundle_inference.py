"""Single-window inference API for the verified Aura raw/de-hum live bundle."""

import numpy as np

import fit
from dehum_live import classify_samples as classify_dehum_samples


def classify_samples(bundle, time, emg, imu, imu_new):
    """Classify one raw 1.4-second action window with a trusted live bundle.

    The bundle must be the locally verified ``device_blend_live.joblib`` artifact.
    No session statistics, neighboring actions, labels, or protocol priors are used.
    """
    _, raw_probability = fit.classify_samples(
        bundle["raw"], time, emg, imu, imu_new)
    _, hum_probability = classify_dehum_samples(
        bundle["hum"], time, emg, imu, imu_new)
    probability = np.array([
        bundle["raw_weight"] * raw_probability[name]
        + bundle["hum_weight"] * hum_probability[name]
        for name in fit.CLASSES
    ])
    gesture = str(fit.CLASSES[np.argmax(probability)])
    return gesture, dict(zip(fit.CLASSES.tolist(), probability.tolist()))
