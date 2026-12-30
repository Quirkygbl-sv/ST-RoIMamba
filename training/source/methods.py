# Prepares regional signals and fits decoders.

import numpy as np

from data.augment import reconstruction_plan
from training.sensor.methods import features, neural_model as build_model
from source.geometry import check
from source.lcmv import key
from source.parcel import ParcelView
from source.roi import ROIView

MODELS = ("ct_mifnet", "fbcsp_svm", "eegnet", "fbcnet", "eeg_conformer", "msvtnet", "mi_dghcl", "st_roimamba")


def open_view(ds, cfg, subject, fold, stage):
    params = (ds, cfg["protocol"], subject, fold, stage, cfg["split_seed"], cfg["run"])
    if cfg["representation"] == "parcel":
        return ParcelView(*params)
    return ROIView(*params, cfg["selection"])


def check_pair(first, second):
    a, b = first.meta, second.meta
    check(a["stage"] == "train" and b["stage"] == "refit", "projection stages")
    check(first.parcel_names == second.parcel_names and all(a.get(k) == b.get(k) for k in (
        "atlas_sha256", "split_hash", "geometry_sha256", "method", "selected_indices",
        "ranking_sha256")), "source identity or parcel order changed")
    for role in ("train", "val", "test"):
        check(np.array_equal(getattr(first.fold, role), getattr(second.fold, role)), "split drift")


def moments(view, ids):
    total = squares = count = 0
    for x, _ in view.batches(ids):
        total += x.sum(dtype=np.float64)
        squares += np.square(x, dtype=np.float64).sum()
        count += x.size
    mean = float(total/count)
    var = squares/count - mean**2
    check(np.isfinite(var) and var > 0, "invalid source variance")
    return mean, float(np.sqrt(var))


class Input:
    def __init__(self, view, model, mean, scale):
        self.view, self.dataset = view, view.ds
        self.mean, self.scale = mean, scale
        self.picks = view.parcel_names
        self.basis = None
        if model == "fbcsp_svm":

            kernel = view.kernel.astype(float)
            kernel -= kernel.mean(axis=1, keepdims=True)
            u, s, _ = np.linalg.svd(kernel, full_matrices=False)
            rank = int((s > s[0]*1e-6).sum())
            check(rank >= 4, "FBCSP requires at least four independent spatial components")
            if rank < len(kernel):
                self.basis = u[:, :rank].T.astype(np.float32)
                self.picks = list(range(rank))

    def read(self, ids):
        x, y = self.view.read(ids)
        x = (x - self.mean)/self.scale
        if self.basis is not None:
            x = self.basis @ x
        return np.ascontiguousarray(x, dtype=np.float32), y


def inputs(view, cfg, stage, folder):
    if stage == 2 and cfg["model"] != "fbcsp_svm":
        raise ValueError("neural stage two reuses the training transform")
    if cfg["model"] == "mi_dghcl":
        from .mi_dghcl import fit_bank
        return fit_bank(view, cfg, folder)
    fold, ds = view.fold, view.ds
    ids = fold.train if stage == 1 else np.r_[fold.train, fold.val]
    data = Input(view, cfg["model"], *moments(view, ids))
    plan = None
    if cfg["augment"]:
        plan = reconstruction_plan(ds.y, fold, cfg["seed"]+stage, refit=stage == 2)
        np.savetxt(folder / f"parents_stage{stage}.csv", ds.ids.to_numpy()[plan],
                   delimiter=",", fmt="%s")
    if data.basis is not None:
        np.save(folder / f"basis_stage{stage}.npy", data.basis, allow_pickle=False)
    fit = dict(fit_ids_hash=key(ds.ids[ids]), n_fit=len(ids), mean=data.mean, scale=data.scale,
               picks=view.parcel_names, n_components=len(data.picks), source=view.meta,
               stage=stage, n_aug=0 if plan is None else len(plan))
    return data, ids, plan, fit


class LazyFeatures:
    def __init__(self, data, ids, model):
        self.data, self.ids, self.model = data, ids, model
        self.shape = (len(ids), 9 if model == "fbcnet" else 1, len(data.picks), 4*data.dataset.hz)

    def __getitem__(self, rows):
        return features(self.data, self.ids[rows], self.model)[0]


def transform(data, ids, cfg, plan=None):
    if cfg["model"] == "mi_dghcl":
        from .mi_dghcl import Trials
        return Trials(data, ids, cfg), data.dataset.y[ids]
    if cfg["stream"] and cfg["model"] != "fbcsp_svm":
        check(plan is None, "streaming does not support augmentation")
        return LazyFeatures(data, ids, cfg["model"]), data.dataset.y[ids]
    return features(data, ids, cfg["model"], plan)
