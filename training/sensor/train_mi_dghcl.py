# Trains MI-DGHCL on EEG splits.

import argparse
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from project_paths import output_dir
from data.dataset import EEGDataset
from data.storage import CONFIG, DATA, VERSION, digest, write_json
from training.sensor.engine import fingerprint, log
from training.sensor.methods import train_stage
from data.preprocess import SensorView
from training.report import basic, evaluate, summarize
from models import mi_dghcl
from models.mi_dghcl import MIDGHCL, objective


PRESETS = {"bcic2a": (12, 1., .1), "openbmi": (16, .1, .01), "ma2020": (16, .1, .01)}


def model_for(cfg):
    return MIDGHCL(len(cfg["channels"]), cfg["hz"], cfg["classes"], cfg["slices"],
                   cfg["width"], cfg["state"], cfg["projection"], cfg["seed"])


def epoch_batches(ids, people, batch, rng, loso):
    if not loso:
        yield from np.array_split(rng.permutation(ids), math.ceil(len(ids)/batch))
        return
    subjects = np.unique(people[ids])
    if len(subjects) < 2 or batch < 2*len(subjects):
        raise ValueError("batch must allow at least two trials per training subject")
    samples = [rng.permutation(ids[people[ids] == s]) for s in subjects]
    steps = math.ceil(max(map(len, samples))/(batch//len(subjects)))
    if min(map(len, samples)) < 2*steps:
        raise ValueError("insufficient within-subject support for covariance")
    for parts in zip(*(np.array_split(s, steps) for s in samples)):
        yield rng.permutation(np.concatenate(parts))


class AlignedBank:
    def __init__(self, ds, ids, matrix=None):
        from scipy.signal import cheby2
        self.dataset = ds
        self.people = ds.index.subject.to_numpy()
        self.bands = [cheby2(4, 30, [f, f+4], btype="bandpass", fs=ds.hz, output="sos")
                      for f in range(4, 40, 4)]
        if matrix is not None:
            with np.load(matrix, allow_pickle=False) as saved:
                self.pooled = saved["pooled"]
                self.whiten = {int(k): saved[k] for k in saved.files if k != "pooled"}
            return
        self.whiten = {}
        pool = np.zeros((len(ds.channels), len(ds.channels)))

        def inverse_root(cov):
            eig, vec = np.linalg.eigh(cov)
            if not np.isfinite(eig).all() or eig[-1] <= 0:
                raise ValueError("invalid training covariance")
            return (vec / np.sqrt(np.maximum(eig, eig[-1]*1e-6))) @ vec.T

        for s in np.unique(self.people[ids]):
            rows = ids[self.people[ids] == s]
            gram = np.zeros_like(pool)
            for x, _ in ds.batches(rows, unit="uV"):
                z = x.astype(float)
                gram += (z @ z.transpose(0, 2, 1)).sum(0)
            self.whiten[int(s)] = inverse_root(gram/len(rows))
            pool += gram
        self.pooled = inverse_root(pool/len(ids))

    def read(self, ids):
        from scipy.signal import sosfiltfilt
        x, y = self.dataset.read(ids, unit="uV")
        matrices = np.stack([self.whiten.get(int(s), self.pooled) for s in self.people[ids]])
        z = matrices @ x
        out = np.empty((len(ids), len(self.bands), *x.shape[1:]), dtype=np.float32)
        for j, sos in enumerate(self.bands):
            out[:, j] = sosfiltfilt(sos, z, axis=-1)
        return out, y

    def batches(self, ids, batch):
        for i in range(0, len(ids), batch):
            yield self.read(ids[i:i+batch])


@torch.no_grad()
def predict(model, view, ids, cfg):
    model.eval()
    out = []
    for x, _ in view.batches(ids, cfg["batch"] or 64):
        out.append(model(torch.as_tensor(x, device=cfg["device"])).cpu())
    logits = torch.cat(out)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("non-finite predictions")
    return logits.softmax(1).numpy(), F.cross_entropy(
        logits, torch.as_tensor(view.dataset.y[ids])).item()


def fit_stage(folder, ds, fold, cfg, stage, view=None):
    ids = fold.train if stage == 1 else fold.val
    loso = cfg["protocol"] == "LOSO"
    people = ds.index.subject.to_numpy(dtype=np.int64)
    excluded = np.r_[fold.val if stage == 1 else fold.train, fold.test]
    if np.intersect1d(ids, excluded).size or (loso and np.intersect1d(
            people[ids], people[excluded]).size):
        raise ValueError("overlapping trials or subjects")
    n_subjects = len(np.unique(people[ids]))
    batch = cfg["batch"] or (4*n_subjects if loso else 64)
    if stage == 1:
        if cfg["profile"] == "ea_bank":
            view = AlignedBank(ds, ids)
            matrix_path = folder/"alignment_stage1.npz"
            np.savez(matrix_path, pooled=view.pooled, **{str(s): m for s, m in view.whiten.items()})
            fit = dict(alignment_file=matrix_path.name, sha256=digest(matrix_path))
        else:
            view = SensorView.fit(ds, fold, "zscore")
            fit = dict(mean=view.mean, scale=view.scale)
        fit.update(picks=list(ds.channels), fit_ids_hash=fingerprint(ds.ids[ids]), n_fit=len(ids),
                   fit_subjects=np.unique(people[ids]).tolist())
    else:
        fit = json.loads((folder/"fit_stage1.json").read_text())
    fit.update(stage=stage, batch=batch, n_aug=0, optimization_ids_hash=fingerprint(ds.ids[ids]),
               n_optimization=len(ids), optimization_subjects=np.unique(people[ids]).tolist())
    write_json(folder/f"fit_stage{stage}.json", fit)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    model = model_for(cfg).to(cfg["device"])
    path = folder/"checkpoints"/("best_stage1.pt" if stage == 1 else "final.pt")

    def step(optimizer):
        sums = np.zeros(4)
        correct = 0
        for rows in epoch_batches(ids, people, batch, rng, loso):
            x, y = view.read(rows)
            x, y, subjects = (torch.as_tensor(v, device=cfg["device"])
                              for v in (x, y, people[rows]))
            optimizer.zero_grad(set_to_none=True)
            loss, logits, components = objective(model, x, y, subjects, cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            sums += np.r_[loss.item(), components.cpu().numpy()] * len(rows)
            correct += int((logits.detach().argmax(1) == y).sum())
        total, ce, cov, hyp = (sums/len(ids)).tolist()
        return dict(train_loss=total, classification=ce, alignment=cov,
                    hyperbolic=hyp, train_acc=correct/len(ids))

    def validate():
        scores, loss = predict(model, view, fold.val, cfg)
        return dict(loss=loss, accuracy=basic(ds.y[fold.val], scores)["accuracy"])

    def record(stage, epoch, tr, va, improved, elapsed, lr):
        row = dict(stage=stage, epoch=epoch, **tr, val_loss=va["loss"], val_acc=va["accuracy"],
                   selection_metric="val_acc" if stage == 1 else "val_loss", val_used_in_train=stage == 2,
                   is_best=improved, seconds=elapsed, lr=lr)
        with (folder/"epochs.csv").open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if not f.tell():
                writer.writeheader()
            writer.writerow(row)
        log(folder/"train.log", json.dumps(row, allow_nan=False))

    model, selected, stats = train_stage(model, cfg, stage, path, step, validate, record)
    return selected, model, view, stats


def evaluate_fold(folder, ds, fold, cfg, subject, number):
    (folder/"checkpoints").mkdir(parents=True)
    info = dict(run_id=cfg["run_id"], model=cfg["model"], outer_id=subject, fold=number,
                split_hash=cfg["split_hash"], protocol_id=cfg["protocol_id"],
                seed=cfg["seed"], data_status=cfg["data_status"])
    pd.concat([pd.DataFrame(dict(trial_id=ds.ids[getattr(fold, role)], role=role, **info))
               for role in ("train", "val", "test")]).to_csv(folder/"splits.csv", index=False)
    best, model, view, first = fit_stage(folder, ds, fold, cfg, 1)
    del model
    _, final, view, stats = fit_stage(folder, ds, fold, cfg, 2, view)
    scores, _ = predict(final, view, fold.test, cfg)
    metrics = evaluate(folder, ds, fold.test, scores, info, "p")
    metrics.update(info, best_epoch=best, n_train_raw=len(fold.train), n_val=len(fold.val),
                   n_test=len(fold.test), n_refit_raw=len(fold.val), n_refit_aug=0,
                   stop_reason=first["stop_reason"], refit_stop=stats.pop("stop_reason"), **stats)
    write_json(folder/"metrics.json", metrics)
    log(folder/"train.log", json.dumps(metrics, allow_nan=False))
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=CONFIG)
    parser.add_argument("protocol", choices=["SD", "SI", "LOSO"])
    for field in ("subjects", "folds"):
        parser.add_argument("--"+field, type=int, nargs="+")
    for field, default in dict(seed=42, split_seed=42, batch=None, width=32, state=16,
                               slices=None, projection=16,
                               epochs=None, patience=None).items():
        parser.add_argument("--"+field.replace("_", "-"), type=int, default=default)
    for field, default in dict(lr=.001, temperature=.1, curvature=.1,
                               alignment=None, contrast=None).items():
        parser.add_argument("--"+field, type=float, default=default)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--profile", choices=("zscore", "ea_bank"), default="zscore")
    parser.add_argument("--hcl-denominator", choices=("paper", "supcon"), default="paper")
    parser.add_argument("--count-only", action="store_true")
    cfg = vars(parser.parse_args(argv))
    loso = cfg["protocol"] == "LOSO"
    slices, align, contrast = PRESETS[cfg["dataset"]]
    for key, default in dict(epochs=200, patience=200, slices=slices,
                             alignment=align, contrast=contrast).items():
        if cfg[key] is None:
            cfg[key] = default
    for key in ("lr", "slices", "epochs", "patience", "width", "state", "temperature",
                "projection", "curvature",
                "alignment", "contrast"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            parser.error(key+" must be finite and positive")
    others = CONFIG[cfg["dataset"]]["subjects"]-1
    minimum = 2*(others-math.ceil(others/4)) if loso else 1
    if cfg["batch"] is not None and cfg["batch"] < minimum:
        parser.error(f"batch must be at least {minimum}")
    if not 0 <= cfg["seed"] < 2**32:
        parser.error("invalid seed")
    ds = EEGDataset(cfg["dataset"])
    cfg.update(model="mi_dghcl" if loso else "mi_dghcl_ce_only",
               blocks=2, max_coral_subjects=20, default_trials_per_subject=4,
               preset="openbmi" if ds.name == "ma2020" else ds.name,
               doi="10.1016/j.eswa.2026.131477", author_implementation=False,
               classes=len(ds.labels), channels=ds.channels, hz=ds.hz, labels=ds.labels,
               representation="sensor", score_type="probability",
               training_recipe="validation_finetune", fit_scope=["train", "val"], augment=False)
    prototype = model_for(cfg)
    cfg["parameters"] = sum(p.numel() for p in prototype.parameters())
    cfg["trainable"] = sum(p.numel() for p in prototype.parameters() if p.requires_grad)
    print("parameters by module", {name: sum(p.numel() for p in m.parameters())
                                   for name, m in prototype.named_children()})
    print(cfg["model"], cfg["parameters"], "total", cfg["trainable"], "trainable")
    del prototype
    if cfg["count_only"]:
        return
    if not loso:
        print("Single-subject variant: classification only, both domain losses disabled.")
        cfg.update(alignment=0., contrast=0.)
    _, meta = ds.split_info(cfg["protocol"], cfg["split_seed"])
    report = json.loads((DATA/"audit"/ds.name/VERSION/f"seed{cfg['split_seed']}"/"report.json").read_text())
    if report["structural_checks"] != "passed" or report["index_sha256"] != ds.meta["index_sha256"] or (
            report["protocols"][cfg["protocol"]]["split_hash"] != meta["split_hash"]):
        raise ValueError("stale audit")
    full = True
    for name, allowed in (("subjects", sorted(map(int, ds.index.subject.unique()))),
                          ("folds", [1] if loso else list(range(1, 6)))):
        selected = sorted(cfg[name] or allowed)
        if len(set(selected)) != len(selected) or not set(selected) <= set(allowed):
            parser.error("invalid "+name)
        cfg[name] = selected
        full &= selected == allowed
    cfg.update(data_status=report["status"], split_hash=meta["split_hash"],
               protocol_id=meta["protocol_id"], scope="full" if full else "subset",
               run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
               mamba_ssm=version("mamba-ssm"), torch_version=torch.__version__,
               model_sha256=digest(Path(mi_dghcl.__file__)), trainer_sha256=digest(Path(__file__)))
    root = output_dir(__file__)/ds.name/cfg["protocol_id"]/cfg["model"]/cfg["run_id"]
    root.mkdir(parents=True)
    print("RUN", root, flush=True)
    write_json(root/"manifest.json", cfg)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    status = {f"sub-{s:03}/fold-{k:02}": dict(state="pending")
              for s in cfg["subjects"] for k in cfg["folds"]}
    try:
        for s in cfg["subjects"]:
            for k, fold in enumerate(ds.folds(cfg["protocol"], s, cfg["split_seed"]), 1):
                if k not in cfg["folds"]:
                    continue
                name = f"sub-{s:03}/fold-{k:02}"
                status[name] = dict(state="running")
                write_json(root/"status.json", dict(status="incomplete", folds=status))
                try:
                    m = evaluate_fold(root/name, ds, fold, cfg, s, k)
                except Exception as e:
                    status[name] = dict(state="failed", error=repr(e))
                    raise
                status[name] = dict(state="completed", n_test=m["n_test"])
                print(name, m["accuracy"], m["cohen_kappa"], m["auc_roc"], flush=True)
    finally:
        _, summary = summarize(root, status, cfg)
        write_json(root/"status.json", dict(status=summary["status"], folds=status))
        write_json(root/"manifest.json", dict(cfg, status=summary["status"]))
    return root


if __name__ == "__main__":
    main()
