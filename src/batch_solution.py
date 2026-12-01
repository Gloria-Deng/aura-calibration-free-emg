"""Multi-band EMG spatial covariance, Hudgins time-domain, CSP, and IMU representation."""

import numpy as np
from scipy import linalg, signal
from scipy.stats import norm, rankdata

CLASSES = ["rest", "fist", "open", "point", "pinch", "thumb-up"]
_BANDS = ((12.0, 27.0), (27.0, 45.0), (45.0, 82.0))
_FS = 256.0 / 1.4
_UPPER = np.triu_indices(8)


def draw_indices(windows: dict, seed: int) -> np.ndarray:
    """Sample one representative action window per (subject, gesture-run) pair."""
    rng = np.random.RandomState(seed)
    keys = np.stack([windows["subj"], windows["run"]], axis=1)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    return np.array([rng.choice(np.flatnonzero(inverse == g)) for g in range(inverse.max() + 1)])


def ranknorm(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Apply group-wise inverse-normal rank transformation across each recording."""
    x = np.asarray(values, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float32)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        sub = x[idx]
        n = len(idx)
        if n <= 1:
            out[idx] = 0.0
            continue
        for c in range(sub.shape[1]):
            col = sub[:, c]
            ranks = (rankdata(col, method="average") - 0.5) / n
            out[idx, c] = norm.ppf(np.clip(ranks, 1e-4, 1.0 - 1e-4))
    return out


def _band_covariances(emg: np.ndarray) -> np.ndarray:
    n = len(emg)
    covs = np.empty((n, len(_BANDS), 8, 8), dtype=np.float64)
    eye = 1e-3 * np.eye(8)
    for b, band in enumerate(_BANDS):
        sos = signal.butter(3, band, btype="bandpass", fs=_FS, output="sos")
        filt = signal.sosfiltfilt(sos, emg, axis=1)
        c = filt.transpose(0, 2, 1) @ filt / max(filt.shape[1], 1)
        tr = np.maximum(np.trace(c, axis1=1, axis2=2), 1e-12)
        covs[:, b] = c / tr[:, None, None] + eye[None, :, :]
    return covs


def fit_csp_cov(covs: np.ndarray, labels: np.ndarray, n_comp: int = 2, reg: float = 1e-3) -> np.ndarray:
    """Fit one-vs-rest regularized Common Spatial Patterns filters per frequency band."""
    _, n_bands, ch, _ = covs.shape
    n_classes = len(CLASSES)
    filters = np.zeros((n_bands, ch, n_classes * 2 * n_comp), dtype=np.float64)
    eye = reg * np.eye(ch)
    for b in range(n_bands):
        cb = covs[:, b]
        cols = []
        for cls in range(n_classes):
            mask = labels == cls
            c1 = cb[mask].mean(axis=0) + eye if mask.any() else np.eye(ch)
            c0 = cb[~mask].mean(axis=0) + eye if (~mask).any() else np.eye(ch)
            vals, vecs = linalg.eigh(c1, c1 + c0)
            picks = np.r_[np.arange(n_comp), np.arange(ch - n_comp, ch)]
            cols.append(vecs[:, picks])
        filters[b] = np.hstack(cols)
    return filters


def csp_transform(covs: np.ndarray, filters: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Project band covariance matrices through CSP filters and compute log-variance."""
    n, n_bands, _, _ = covs.shape
    feats = []
    for b in range(n_bands):
        w = filters[b]
        proj = np.einsum("ki,nkj,ji->ni", w, covs[:, b], w)
        feats.append(np.log(np.maximum(proj, 1e-12)))
    return ranknorm(np.hstack(feats), groups)


def features(emg: np.ndarray, imu: np.ndarray, groups: np.ndarray, mode: str = "ch") -> dict[str, np.ndarray]:
    """Compute multi-band Hudgins, Riemann log-covariance, IMU, and raw band covariance blocks."""
    covs = _band_covariances(emg)
    h_list, r_list = [], []
    for b, band in enumerate(_BANDS):
        sos = signal.butter(3, band, btype="bandpass", fs=_FS, output="sos")
        x = signal.sosfiltfilt(sos, emg, axis=1)
        mav = np.log1p(np.mean(np.abs(x), axis=1))
        rms = np.log(np.maximum(np.sqrt(np.mean(x ** 2, axis=1)), 1e-12))
        wl = np.log1p(np.mean(np.abs(np.diff(x, axis=1)), axis=1))
        zc = np.mean(np.diff(np.signbit(x), axis=1), axis=1)
        ssc = np.mean(np.diff(np.signbit(np.diff(x, axis=1))), axis=1)
        h_list.extend([mav, rms, wl, zc, ssc])

        vals, vecs = np.linalg.eigh(covs[:, b])
        log_c = (vecs * np.log(np.maximum(vals, 1e-12))[:, None, :]) @ vecs.transpose(0, 2, 1)
        r_list.append(log_c[:, _UPPER[0], _UPPER[1]])

    m_list = []
    for block in (imu[:, :, :3], imu[:, :, 3:]):
        mag = np.linalg.norm(block, axis=2)
        jerk = np.linalg.norm(np.diff(block, axis=1), axis=2)
        m_list.extend([
            np.log1p(np.mean(mag, axis=1))[:, None],
            np.log1p(np.std(mag, axis=1))[:, None],
            np.log1p(np.quantile(mag, 0.9, axis=1))[:, None],
            np.log1p(np.mean(jerk, axis=1))[:, None],
            np.log1p(np.std(block, axis=1)),
        ])

    return {
        "H": ranknorm(np.column_stack(h_list), groups),
        "R": ranknorm(np.column_stack(r_list), groups),
        "M": ranknorm(np.column_stack(m_list), groups),
        "C": covs.astype(np.float32),
    }
