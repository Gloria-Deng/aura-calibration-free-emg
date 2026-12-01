"""Aura deep v1: subject-held-out 1D conv net on raw EMG/IMU windows.

Reads the v2 XLSX files, rebuilds guided-only 1.4 s windows (same rules as
prepare_clean), trains a compact two-branch conv net with GroupKFold over the
28 train recordings, and writes test probabilities plus held-out validation
probabilities for offline blending. Per-window centring follows the live
protocol; amplitude scaling uses per-recording (train) / per-file (test)
channel statistics from unlabeled inputs only.
"""
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

try:  # fast excel engine; openpyxl fallback is fine
    import python_calamine  # noqa: F401
    ENGINE = "calamine"
except Exception:
    subprocess.run(["pip", "install", "-q", "python-calamine"], check=False)
    ENGINE = "calamine"

DATA = Path("/kaggle/input/vr-calibration-free-emg-challenge-pieeg")
WORK = Path("/kaggle/working")
EMG = [f"ch{i}" for i in range(1, 9)]
IMU = ["ax", "ay", "az", "gx", "gy", "gz"]
CLASSES = ["rest", "fist", "open", "point", "pinch", "thumb-up"]
SEED = 2026
torch.manual_seed(SEED)
np.random.seed(SEED)


def resample_rows(x, n):
    T = x.shape[0]
    if T == n:
        return x.astype(np.float32)
    idx = np.linspace(0, T - 1, n)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (idx - lo)[:, None]
    return ((1 - w) * x[lo] + w * x[hi]).astype(np.float32)


def emg_from_block(b):
    return resample_rows(b[EMG].to_numpy(np.float32), 256)


def imu_from_block(b):
    sub = b[b.imu_new == 1]
    if len(sub) < 6:
        sub = b
    x = sub[IMU].to_numpy(np.float32)
    t = sub.t.to_numpy(np.float64)
    if t[-1] <= t[0]:
        t = t[0] + np.arange(len(t)) * 1e-3
    grid = np.linspace(t[0], t[-1], 64)
    return np.stack([np.interp(grid, t, x[:, c]) for c in range(x.shape[1])], 1).astype(np.float32)


def centre(x):
    return x - x.mean(0, keepdims=True)


DATASET = Path("/kaggle/input/aura-emg-v2-window-cache/cache")
CANDIDATES = [
    DATASET,
    Path("/kaggle/input/competitions/aura-emg-v2-window-cache/cache"),
    Path("/kaggle/input/competitions/vr-calibration-free-emg-challenge-pieeg"),
    DATA,
]


def resolve_cache():
    print("input listing:", os.listdir("/kaggle/input"), flush=True)
    for root in CANDIDATES:
        try:
            subs = os.listdir(root)
            print("probe", root, subs[:6], flush=True)
        except Exception as exc:
            print("probe", root, "missing", flush=True)
            continue
        if (root / "train_1.parquet").exists():
            print("using parquet cache", root, flush=True)
            return root
        if list((root / "train").glob("*.xlsx")):
            cache = WORK / "cache"
            cache.mkdir(exist_ok=True)
            for split in ("train", "test"):
                for f in sorted((root / split).glob("*.xlsx")):
                    dest = cache / (f.stem + ".parquet")
                    if dest.exists():
                        continue
                    cols = ["t", "imu_new"] + EMG + IMU + (
                        ["label", "label_source"] if split == "train" else ["action_id"])
                    try:
                        frame = pd.read_excel(f, usecols=cols, engine=ENGINE)
                    except Exception:
                        frame = pd.read_excel(f, usecols=cols, engine="openpyxl")
                    frame.to_parquet(dest, index=False)
                    print("cached", f.stem, len(frame), flush=True)
            return cache
    raise FileNotFoundError("no aura data mount found under /kaggle/input")


def build_train(cache):
    E, I, Y, G = [], [], [], []
    for path in sorted(Path(cache).glob("train_*.parquet")):
        g = int(path.stem.split("_")[1])
        d = pd.read_parquet(path)
        boundary = d.label.ne(d.label.shift()) | d.label_source.ne(d.label_source.shift())
        runs = boundary.cumsum()
        for _, b in d.groupby(runs, sort=False):
            if b.label_source.iloc[0] != "guided" or b.label.iloc[0] not in CLASSES:
                continue
            t = b.t.to_numpy()
            dur = t[-1] - t[0]
            if dur < 1.38:
                continue
            offsets = np.linspace(0, max(0.0, dur - 1.4), max(1, int((dur - 1.4) / 0.35) + 2))
            if dur < 1.6:
                offsets = np.array([max(0.0, (dur - 1.4) / 2)])
            for off in offsets:
                bb = b[(b.t >= t[0] + off) & (b.t < t[0] + off + 1.4)]
                if len(bb) < 40 or bb.t.max() - bb.t.min() < 1.3:
                    continue
                E.append(centre(emg_from_block(bb)))
                I.append(centre(imu_from_block(bb)))
                Y.append(CLASSES.index(b.label.iloc[0]))
                G.append(g)
    out = dict(emg=np.stack(E), imu=np.stack(I), y=np.array(Y), subj=np.array(G))
    print("train windows", out["emg"].shape, np.bincount(out["y"]), flush=True)
    return out


def build_test(cache):
    ids, E, I, Fc = [], [], [], []
    for f in sorted(Path(cache).glob("test_*.parquet")):
        d = pd.read_parquet(f)
        for aid, b in d.groupby("action_id", sort=True):
            ids.append(aid)
            Fc.append(f.stem)
            E.append(centre(emg_from_block(b)))
            I.append(centre(imu_from_block(b)))
    out = dict(ids=np.array(ids), files=np.array(Fc), emg=np.stack(E), imu=np.stack(I))
    print("test windows", out["emg"].shape, flush=True)
    return out


def channel_scale(emg, imu, groups):
    """Per-recording channel std (train) or per-file (test) on unlabeled inputs."""
    emg_s = np.ones_like(emg)
    imu_s = np.ones_like(imu)
    for g in np.unique(groups):
        m = groups == g
        es = emg[m].std(axis=(0, 1)) + 1e-6
        isx = imu[m].std(axis=(0, 1)) + 1e-6
        emg_s[m] = es[None, None, :]
        imu_s[m] = isx[None, None, :]
    return emg / emg_s, imu / imu_s


class Block(nn.Module):
    def __init__(self, cin, cout, k):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, padding=k // 2)
        self.bn = nn.BatchNorm1d(cout)

    def forward(self, x):
        return F.gelu(self.bn(self.conv(x)))


class Net(nn.Module):
    def __init__(self, n_cls=6):
        super().__init__()
        self.emg = nn.Sequential(Block(8, 32, 5), Block(32, 64, 5), Block(64, 128, 3))
        self.imu = nn.Sequential(Block(6, 24, 3), Block(24, 48, 3), Block(48, 96, 3))
        self.head = nn.Sequential(nn.Linear(128 + 96 + 224, 128), nn.GELU(),
                                  nn.Dropout(0.3), nn.Linear(128, n_cls))

    def forward(self, e, i):
        e = self.emg(e)
        i = self.imu(i)
        feat = torch.cat([e.mean(-1), e.amax(-1), i.mean(-1), i.amax(-1)], 1)
        return self.head(feat)


def augment(e, i):
    if torch.rand(()) < 0.8:
        e = e + torch.randn_like(e) * 0.05
        i = i + torch.randn_like(i) * 0.03
    if torch.rand(()) < 0.8:
        g = (0.85 + 0.3 * torch.rand(e.shape[0], e.shape[1], 1, device=e.device))
        e = e * g
    if torch.rand(()) < 0.5:
        s = torch.randint(-10, 11, (1,)).item()
        e = torch.roll(e, s, dims=2)
    if torch.rand(()) < 0.3:
        drop = (torch.rand(e.shape[0], e.shape[1], 1, device=e.device) < 0.15)
        e = e * (~drop)
    return e, i


def macro_f1(y, pred):
    f1s = []
    for c in range(6):
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def run():
    cache = resolve_cache()
    tr = build_train(cache)
    te = build_test(cache)
    tr_e, tr_i = channel_scale(tr["emg"], tr["imu"], tr["subj"])
    te_e, te_i = channel_scale(te["emg"], te["imu"], te["files"])
    tr_e = np.ascontiguousarray(np.transpose(tr_e, (0, 2, 1)))
    tr_i = np.ascontiguousarray(np.transpose(tr_i, (0, 2, 1)))
    te_e = np.ascontiguousarray(np.transpose(te_e, (0, 2, 1)))
    te_i = np.ascontiguousarray(np.transpose(te_i, (0, 2, 1)))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_folds = 5
    val_probs = np.zeros((len(tr["y"]), 6), dtype=np.float32)
    test_probs = np.zeros((len(te["ids"]), 6), dtype=np.float32)
    gkf = GroupKFold(n_splits=n_folds)
    y_all = tr["y"]
    for fold, (trn, held) in enumerate(gkf.split(y_all, groups=tr["subj"]), 1):
        xe = torch.tensor(tr_e[trn], dtype=torch.float32)
        xi = torch.tensor(tr_i[trn], dtype=torch.float32)
        yy = torch.tensor(y_all[trn], dtype=torch.long)
        counts = np.bincount(y_all[trn], minlength=6).astype(np.float64)
        w = torch.tensor((1.0 / np.maximum(counts, 1)) ** 0.5, dtype=torch.float32)
        w = (w / w.mean()).to(device)
        he = torch.tensor(tr_e[held], dtype=torch.float32).to(device)
        hi = torch.tensor(tr_i[held], dtype=torch.float32).to(device)
        hy = y_all[held]

        model = Net().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        steps = int(np.ceil(len(trn) / 64))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25 * steps)
        best_f1, best_state = -1.0, None
        bs = 64
        for epoch in range(25):
            model.train()
            perm = torch.randperm(len(trn))
            for s in range(steps):
                idx = perm[s * bs:(s + 1) * bs]
                e = xe[idx].to(device)
                i = xi[idx].to(device)
                e, i = augment(e, i)
                loss = F.cross_entropy(model(e, i), yy[idx].to(device), weight=w)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            model.eval()
            with torch.no_grad():
                out = []
                for s in range(0, len(he), 256):
                    out.append(F.softmax(model(he[s:s + 256], hi[s:s + 256]), 1).cpu())
                vp = torch.cat(out).numpy()
            f1 = macro_f1(hy, vp.argmax(1))
            if f1 > best_f1:
                best_f1 = f1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            print(f"fold {fold} epoch {epoch} heldF1 {f1:.4f} best {best_f1:.4f}", flush=True)
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            out = []
            for s in range(0, len(he), 256):
                out.append(F.softmax(model(he[s:s + 256], hi[s:s + 256]), 1).cpu())
            val_probs[held] = torch.cat(out).numpy()
            tE = torch.tensor(te_e, dtype=torch.float32)
            tI = torch.tensor(te_i, dtype=torch.float32)
            tout = []
            for s in range(0, len(tE), 256):
                tout.append(F.softmax(model(tE[s:s + 256].to(device), tI[s:s + 256].to(device)), 1).cpu())
            test_probs += torch.cat(tout).numpy() / n_folds
        print(f"fold {fold} done bestF1 {best_f1:.4f}", flush=True)

    val_f1 = macro_f1(y_all, val_probs.argmax(1))
    print("OOF macro-F1", round(val_f1, 5), flush=True)

    sub = pd.DataFrame({"action_id": te["ids"],
                        "gesture": [CLASSES[c] for c in test_probs.argmax(1)]})
    sample_path = DATASET / "sample_submission.csv"
    if not sample_path.exists():
        sample_path = Path("/kaggle/input/competitions/aura-emg-v2-window-cache/cache/sample_submission.csv")
    if not sample_path.exists():
        sample_path = DATA / "sample_submission.csv"
    sample = pd.read_csv(sample_path)
    sub = sub.set_index("action_id").loc[sample.action_id].reset_index()
    sub.to_csv(WORK / "submission.csv", index=False)
    np.savez_compressed(WORK / "aura_deep_probs.npz", ids=te["ids"], p=test_probs,
                        val_probs=val_probs, y=y_all, subj=tr["subj"], classes=np.array(CLASSES))
    print("SAVED", flush=True)


if __name__ == "__main__":
    run()
