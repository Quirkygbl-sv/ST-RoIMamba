# Estimates LCMV filters and reconstructs source signals.

import hashlib
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from data.storage import CONFIG, digest
from .geometry import check, info_for

PARAMS = dict(reg=.05, pick_ori="max-power", weight_norm="unit-noise-gain",
              reduce_rank=True, noise_cov=None, depth=None, inversion="matrix")


def prepare(x):
    x = np.array(x, dtype=np.float64, copy=True)
    check(x.ndim == 3 and x.shape[1:] in {(62, 800), (22, 1000), (62, 1000)} and np.isfinite(x).all(), "invalid EEG")
    x -= x.mean(-1, keepdims=True)
    x -= x.mean(1, keepdims=True)
    return x


def task_rows(ds, allowed):
    rows = np.sort(allowed[ds.index.source_kind.to_numpy()[allowed] == "task"])
    expected = [0, 1, 2, 3] if ds.name == "bcic2a" else [0, 1]
    check(np.array_equal(np.unique(ds.y[rows]), expected), "task labels")
    return rows


def fit_indices(ds, fold, protocol, subject, stage):
    check(stage in ("train", "refit") and protocol in ("SD", "SI", "LOSO"), "protocol/stage")
    fold.check(ds.y)
    allowed = fold.train if stage == "train" else np.r_[fold.train, fold.val]
    rows = task_rows(ds, allowed)
    if protocol == "LOSO":
        people = ds.index.subject.to_numpy()
        check(np.all(people[fold.test] == subject) and subject not in people[rows], "LOSO test")
        if stage == "train":
            check(not np.intersect1d(people[rows], people[fold.val]).size, "LOSO validation")
    else:
        check(np.all(ds.index.subject.to_numpy()[rows] == subject), "subject mismatch")
    return rows


def key(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


class Moments:
    def __init__(self, ds):
        self.ds = ds
        self.cache = {}

    def covariance(self, ids, info):
        missing = np.array([i for i in ids if i not in self.cache], dtype=int)
        for start in range(0, len(missing), 32):
            rows = missing[start:start+32]
            x = prepare(self.ds.read(rows)[0])
            self.cache.update(zip(rows, x @ x.transpose(0, 2, 1)))
        nfree = len(ids)*int(4*info["sfreq"]) - 1
        gram = np.zeros((len(info.ch_names), len(info.ch_names)))
        for i in ids:
            gram += self.cache[i]
        return mne.Covariance(gram/nfree, info.ch_names, [], info["projs"], nfree,
                              method="empirical")


def epochs(x, info):
    e = mne.EpochsArray(x, info, baseline=None, proj=False, verbose=False)
    if not e.info["projs"]:
        e.set_eeg_reference("average", projection=True, verbose=False)
    return e.apply_proj(verbose=False)


def load_geometry(root, ds):
    meta = json.loads((root / "geometry.json").read_text())
    for name, sha in meta["files"].items():
        check(digest(root / name) == sha, "geometry checksum")
    table = pd.read_csv(root / "cap.csv")
    info = info_for(table, ds.name)
    fwd = mne.read_forward_solution(root / f"{ds.name}-fwd.fif", verbose=False)
    check(meta["dataset"] == ds.name and ds.meta["unit"] == "V" and info["sfreq"] == ds.hz and
          info.ch_names == ds.channels == fwd["sol"]["row_names"], "EEG layout mismatch")
    check(np.allclose([c["loc"][:3] for c in fwd["info"]["chs"]],
                      [c["loc"][:3] for c in info["chs"]]), "forward location mismatch")
    return info, fwd


def estimate(moments, rows, info, fwd, verify_cov=False):
    channels = len(info.ch_names)
    avg_info = epochs(np.zeros((1, channels, int(4*info["sfreq"]))), info).info
    cov = moments.covariance(rows, avg_info)
    eig = np.linalg.eigvalsh(cov.data)
    rank = int(np.linalg.matrix_rank(cov.data))
    check(rank == channels - 1 and eig[0] >= -eig[-1]*1e-12, f"unexpected EEG rank {rank}")
    if verify_cov:

        x = moments.ds.read(rows[:320])[0].astype(float)
        x -= x.mean(axis=2, keepdims=True)
        ref = mne.compute_covariance(epochs(x, info).apply_baseline((None, None), verbose=False),
                                     method="empirical", rank={"eeg": rank},
                                     verbose=False)
        actual = moments.covariance(rows[:320], avg_info)
        np.testing.assert_allclose(actual.data, ref.data, rtol=1e-8, atol=1e-23)
    filters = mne.beamformer.make_lcmv(avg_info, fwd, cov, rank={"eeg": rank},
                                       verbose=False, **PARAMS)
    check(filters["ch_names"] == info.ch_names and not filters["is_free_ori"], "LCMV layout")
    transform = filters["whitener"]
    if transform is None:
        transform = filters["proj"]
    kernel = filters["weights"] @ transform
    check(np.isfinite(kernel).all() and np.all(np.linalg.norm(kernel, axis=1) > 0),
          "invalid beamformer")
    vertices = filters["vertices"]
    for hemi, src in zip(vertices, fwd["src"]):
        check(np.array_equal(hemi, src["vertno"]), "vertex order")

    x = moments.ds.read(rows[:1])[0].astype(float)
    x -= x.mean(-1, keepdims=True)
    stc = mne.beamformer.apply_lcmv_epochs(epochs(x, info), filters, verbose=False)[0]
    pred = kernel @ prepare(x)[0]
    error = float(np.linalg.norm(pred-stc.data)/np.linalg.norm(stc.data))
    check(error < 1e-10, "MNE parity")
    return dict(kernel=kernel, covariance=cov.data, lh=vertices[0], rh=vertices[1],
                orientation=filters["max_power_ori"]), dict(
                    rank=rank, relative_error=error, nfree=cov["nfree"],
                    condition=float(eig[-1]/eig[1]),
                    peak_variance_channel=info.ch_names[int(np.argmax(np.diag(cov.data)))],
                    peak_variance_fraction=float(np.max(np.diag(cov.data))/np.trace(cov.data)))


class SourceView:
    def __init__(self, ds, root, protocol, subject, fold=1, stage="train", seed=42):
        root = Path(root)
        check(ds.hz == CONFIG[ds.name]["hz"] and ds.meta["unit"] == "V", "sampling/unit")
        _, meta = ds.split_info(protocol, seed)
        splits = list(ds.folds(protocol, subject, seed))
        check(1 <= fold <= len(splits), "fold")
        self.fold = splits[fold-1]
        ids = fit_indices(ds, self.fold, protocol, subject, stage)
        folder = root / protocol / f"sub-{subject:03}" / f"fold-{fold:02}" / stage
        self.meta = m = json.loads((folder / "metadata.json").read_text())
        self.fit_ids = (folder / "fit_ids.txt").read_text().splitlines()
        check(self.fit_ids == ds.ids[ids].tolist() and m["fit_count"] == len(ids), "fit list")
        check(m["dataset"] == ds.name and m["hz"] == ds.hz and m["seed"] == seed
              and m["split_hash"] == meta["split_hash"] and m["channels"] == ds.channels
              and m["stage"] == stage and m["fold"] == fold and m["subject"] == subject
              and m["protocol"] == protocol and m["index_sha256"] == ds.meta["index_sha256"]
              and m["fit_hash"] == key(ds.ids[ids]) and m["data_sha256"] == digest(ds.folder / "manifest.json")
              and m["operator_sha256"] == digest(folder / "operator.npz"), "operator mismatch")
        with np.load(folder / "operator.npz", allow_pickle=False) as z:
            self.kernel = z["kernel"]
            self.vertices = (z["lh"], z["rh"])
        check(self.kernel.shape == (sum(map(len, self.vertices)), len(ds.channels))
              and np.isfinite(self.kernel).all(), "invalid operator")
        self.ds = ds
        self.allowed = np.r_[self.fold.train, self.fold.val, self.fold.test]

    def read(self, ids):
        check(np.isin(ids, self.allowed).all(), "trial outside this split")
        x, y = self.ds.read(ids)
        result = (self.kernel @ prepare(x)).astype(np.float32)
        check(np.isfinite(result).all(), "nonfinite source")
        return result, y

    def batches(self, ids, batch_size=4):
        check(batch_size > 0, "batch size")
        for i in range(0, len(ids), batch_size):
            yield self.read(ids[i:i+batch_size])
