# Trains and verifies MI-DGHCL with fold-specific regional alignment and filter banks.

import json
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.signal import cheby2, sosfiltfilt

from data.storage import digest
from models.mi_dghcl_source import MIDGHCLSource, objective
from project_paths import CODE_ROOT
from source.geometry import check
from source.lcmv import key
from training.report import basic
from training.sensor.methods import batches, train_stage


def configure(cfg):
    settings = json.loads((CODE_ROOT / "configs/mi_dghcl.json").read_text())
    preset = settings.pop("datasets")[cfg["dataset"]]
    cfg.update(settings)
    cfg.update(preset)
    cfg.update(profile="region_ea_bank", author_implementation=False,
               reference="10.1016/j.eswa.2026.131477", hcl_denominator="eq17",
               band_fusion="mean", alignment_scope="train_subject_or_pooled_train")
    check(not cfg["augment"], "MI-DGHCL uses unaugmented regional trials")
    if cfg["protocol"] != "LOSO":
        cfg["alignment"] = 0.
    else:
        check(cfg["batch"] >= 4, "LOSO requires at least four trials per batch")


def balanced_rows(subjects, batch, rng):
    domains = np.unique(subjects)
    check(len(domains) > 1 and batch >= 4, "invalid domain batch")
    groups = [rng.permutation(np.flatnonzero(subjects == s)) for s in domains]
    n = len(groups[0])
    check(n >= 2 and n % 2 == 0 and all(len(g) == n for g in groups),
          "expected equal even trial counts across LOSO subjects")
    order = rng.permutation(len(domains))
    pairs = np.stack(groups)[order].reshape(len(domains), -1, 2).transpose(1, 0, 2).reshape(-1, 2)
    capacity = batch // 2
    if len(pairs) % capacity == 1 and capacity == 2:
        raise ValueError("cannot allocate a singleton subject pair with this batch size")
    for start in range(0, len(pairs), capacity):
        stop = min(start + capacity, len(pairs))
        if len(pairs) - stop == 1:
            stop -= 1
        if len(pairs) - start == 1:
            start -= 1
        yield rng.permutation(pairs[start:stop].ravel())


def whitener(gram, floor):
    values, vectors = np.linalg.eigh(gram)
    check(np.isfinite(values).all() and values[-1] > 0, "invalid alignment matrix")
    weights = np.maximum(values, values[-1] * floor) ** -0.5
    return (vectors * weights) @ vectors.T


class RegionBank:
    def __init__(self, view, cfg):
        self.view = view
        self.dataset = view.ds
        self.people = view.ds.index.subject.to_numpy(dtype=np.int64)
        self.picks = view.parcel_names
        self.filters = [cheby2(cfg["filter_order"], cfg["stop_attenuation"], edges,
                               btype="bandpass", fs=view.ds.hz, output="sos")
                        for edges in cfg["bands"]]

    def fit(self, ids, floor):
        self.domains = np.unique(self.people[ids])
        samples = 4 * self.dataset.hz
        pooled = np.zeros((len(self.picks), len(self.picks)))
        matrices = []
        for subject in self.domains:
            rows = ids[self.people[ids] == subject]
            gram = np.zeros_like(pooled)
            for x, _ in self.view.batches(rows):
                flat = x.transpose(1, 0, 2).reshape(len(self.picks), -1).astype(np.float64)
                gram += flat @ flat.T
            pooled += gram
            matrices.append(whitener(gram / (len(rows) * samples), floor))
        self.matrices = np.stack(matrices + [whitener(pooled / (len(ids) * samples), floor)])
        self.lookup = {s: i for i, s in enumerate(self.domains)}

    def read(self, ids):
        x, _ = self.view.read(ids)
        indices = [self.lookup.get(s, -1) for s in self.people[ids]]
        aligned = self.matrices[indices] @ x
        filtered = np.empty((len(ids), len(self.filters), *x.shape[1:]), dtype=np.float32)
        for i, sos in enumerate(self.filters):
            filtered[:, i] = sosfiltfilt(sos, aligned, axis=-1)
        check(np.isfinite(filtered).all(), "non-finite filter bank output")
        return filtered


class Trials:
    def __init__(self, bank, ids, cfg):
        self.bank, self.ids = bank, ids
        self.subjects = bank.people[ids]
        self.shape = (len(ids), len(bank.filters), len(bank.picks), cfg["hz"] * 4)
        self.cache = None
        if not cfg["stream"] and np.prod(self.shape) * 4 <= 32 * 2**30:
            self.cache = np.empty(self.shape, dtype=np.float32)
            chunk = max(2, min(32, 512 // len(bank.picks)))

            def prepare(start):
                rows = slice(start, start + chunk)
                self.cache[rows] = bank.read(ids[rows])

            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(prepare, range(0, len(ids), chunk)))

    def __getitem__(self, rows):
        return self.cache[rows] if self.cache is not None else self.bank.read(self.ids[rows])


def fit_bank(view, cfg, folder):
    bank = RegionBank(view, cfg)
    ids = view.fold.train
    bank.fit(ids, cfg["ea_floor"])
    path = folder / "alignment.npz"
    np.savez(path, domains=bank.domains, matrices=bank.matrices)
    fit = dict(fit_ids_hash=key(view.ds.ids[ids]), n_fit=len(ids), picks=bank.picks,
               n_components=len(bank.picks), source=view.meta, stage=1, n_aug=0,
               alignment_sha256=digest(path), fit_subjects=bank.domains.tolist())
    return bank, ids, None, fit


def restore_bank(view, cfg, folder, fit):
    path = folder / "alignment.npz"
    check(digest(path) == fit["alignment_sha256"], "alignment checksum")
    bank = RegionBank(view, cfg)
    with np.load(path, allow_pickle=False) as saved:
        bank.domains = saved["domains"]
        bank.matrices = saved["matrices"]
    check(np.array_equal(np.unique(bank.people[view.fold.train]), bank.domains)
          and bank.domains.tolist() == fit["fit_subjects"]
          and bank.matrices.shape == (len(bank.domains)+1, len(bank.picks), len(bank.picks))
          and np.isfinite(bank.matrices).all(), "alignment provenance")
    bank.lookup = {s: i for i, s in enumerate(bank.domains)}
    return bank


def train_region(train, valid, cfg, stage, selected, path, record):
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data, labels = train
    model = MIDGHCLSource(data.shape[2], cfg).to(cfg["device"])

    def step(optimizer):
        scores = np.empty((len(labels), cfg["classes"]))
        totals = np.zeros(4)
        batch = cfg["batch"]
        if cfg["protocol"] == "LOSO":
            groups = balanced_rows(data.subjects, batch, rng)
        else:
            order = rng.permutation(len(labels))
            groups = (order[i:i+batch] for i in range(0, len(order), batch))
        for rows in groups:
            x, y, domains = (torch.as_tensor(v, device=cfg["device"])
                             for v in (data[rows], labels[rows], data.subjects[rows]))
            optimizer.zero_grad(set_to_none=True)
            loss, logits, parts = objective(model, x, y, domains, cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError("MI-DGHCL loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            scores[rows] = logits.detach().softmax(1).cpu().numpy()
            totals += torch.cat([loss.detach().view(1), parts]).cpu().numpy() * len(rows)
        loss, ce, da, hcl = (totals / len(labels)).tolist()
        return dict(basic(labels, scores), loss=loss, classification=ce, alignment=da, hyperbolic=hcl)

    def validate():
        scores, loss = batches(model, valid, cfg)
        return dict(basic(valid[1], scores), loss=loss)

    return train_stage(model, cfg, stage, path, step, validate, record)
