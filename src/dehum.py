"""Window-local zero-phase IIR powerline hum removal for 8-channel EMG windows."""

import numpy as np
from scipy import signal


def dehum(
    emg: np.ndarray,
    fs: float = 256.0 / 1.4,
    fundamentals: tuple[float, ...] = (50.0, 60.0),
    q: float = 28.0,
) -> np.ndarray:
    """Apply zero-phase notch filters at 50 Hz / 60 Hz and sub-Nyquist harmonics."""
    arr = np.asarray(emg, dtype=np.float64)
    single = arr.ndim == 2
    x = arr[None, :, :] if single else arr.copy()
    nyquist = 0.5 * fs
    freqs = []
    for base in fundamentals:
        k = 1
        while k * base < nyquist - 2.0:
            freqs.append(k * base)
            k += 1
    out = x
    for f0 in sorted(set(freqs)):
        b, a = signal.iirnotch(f0, q, fs=fs)
        if out.shape[1] > 12:
            out = signal.filtfilt(b, a, out, axis=1)
    out = out - out.mean(axis=1, keepdims=True)
    return (out[0] if single else out).astype(np.float32)
