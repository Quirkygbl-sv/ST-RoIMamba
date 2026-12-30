# Ranks regions by classifier weights and stability.

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.signal import welch
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .geometry import check
from .lcmv import prepare

BANDS = ((8, 13), (13, 20), (20, 30))
FEATURES = ("log_mu", "log_beta_low", "log_beta_high", "log_var", "mobility", "complexity")


@dataclass(frozen=True)
class Selection:
    grid: tuple = (16, 24, 32, 48, 64, 80)
    tolerance: float = .005
    c: float = .1
    penalty: float = 1.
    alpha: float = 1.
    epsilon: float = 1e-6
    folds: int = 5
    repeats: int = 2
    top_fraction: float = .25


def features(x, hz):
    check(x.ndim == 3 and x.shape[-1] == 4*hz and np.isfinite(x).all(), "parcel data")
    freq, psd = welch(x, fs=hz, window="hann", nperseg=2*hz, noverlap=hz, axis=-1)
    df = freq[1] - freq[0]
    floor = 1e-30
    logs = []
    for lo, hi in BANDS:
        power = psd[..., (freq >= lo) & (freq < hi)].sum(-1) * df
        logs.append(np.log(np.maximum(power, floor)))
    var = x.var(axis=-1)
    d1 = np.diff(x, axis=-1)
    v1 = d1.var(axis=-1)
    v2 = np.diff(d1, axis=-1).var(axis=-1)
    mobility = np.sqrt(v1 / np.maximum(var, floor))
    complexity = np.sqrt(v2 / np.maximum(v1, floor)) / np.maximum(mobility, 1e-15)
    values = np.stack([*logs, np.log(np.maximum(var, floor)), mobility, complexity], axis=-1)
    check(np.isfinite(values).all(), "nonfinite features")
    return values


def extract(ds, ids, kernel, batch=8):
    out = np.empty((len(ids), len(kernel), len(FEATURES)), dtype=np.float32)
    for start in range(0, len(ids), batch):
        x, _ = ds.read(ids[start:start+batch])
        out[start:start+len(x)] = features(kernel @ prepare(x), ds.hz)
    return out


def scale(train, val=None):
    scaler = StandardScaler().fit(train)

    flat = scaler.var_ < 1e-14
    def transform(x):
        z = scaler.transform(x)
        z[:, flat] = 0
        return z
    return transform(train), transform(val) if val is not None else None


def classifier(x, y, cfg, seed):

    model = LinearSVC(C=cfg.c, class_weight="balanced", dual=False,
                      max_iter=10000, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(x, y)


def aggregate(weights, cfg):
    check(len(weights) >= 2 and cfg.alpha >= 0 and cfg.penalty >= 0, "stability parameters")
    mean = weights.mean(0)
    std = weights.std(0, ddof=1)
    n = int(np.ceil(cfg.top_fraction * len(mean)))
    top = np.argsort(-weights, axis=1, kind="stable")[:, :n]
    freq = np.bincount(top.ravel(), minlength=len(mean)) / len(weights)
    score = mean * freq**cfg.alpha / (1 + cfg.penalty * std / (mean + cfg.epsilon))
    order = np.lexsort((np.arange(len(mean)), -freq, -mean, -score))
    return order, dict(mean=mean, std=std, frequency=freq, score=score)


def rank(x, y, cfg, seed):
    n, parcels, dims = x.shape
    flat = x.reshape(n, -1)
    check(np.unique(y, return_counts=True)[1].min() >= cfg.folds, "insufficient class size")
    cv = RepeatedStratifiedKFold(n_splits=cfg.folds, n_repeats=cfg.repeats, random_state=seed)
    weights = []
    for i, (take, _) in enumerate(cv.split(flat, y)):
        scaled, _ = scale(flat[take])
        model = classifier(scaled, y[take], cfg, seed+i)
        w = np.abs(model.coef_).reshape(-1, parcels, dims).mean(axis=(0, 2))
        check(np.isfinite(w).all() and w.sum() > 0, "unusable weights")
        weights.append(w / w.sum())
    return aggregate(np.asarray(weights), cfg)


def score_grid(train, y, val, truth, order, cfg, seed):
    x, z = scale(train[:, order].reshape(len(y), -1), val[:, order].reshape(len(truth), -1))
    result = []
    for k in cfg.grid:
        check(0 < k <= len(order), "invalid K")
        end = k * train.shape[2]
        model = classifier(x[:, :end], y, cfg, seed)
        result.append(float(f1_score(truth, model.predict(z[:, :end]), average="macro")))
    return result


def choose_k(scores, cfg):
    means = np.mean(scores, axis=0)
    check(np.isfinite(means).all() and len(means) == len(cfg.grid), "invalid proxy curve")
    k = min(k for k, score in zip(cfg.grid, means) if score >= max(means)-cfg.tolerance)
    return k, means
