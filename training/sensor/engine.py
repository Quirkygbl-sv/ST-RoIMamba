# Runs two-stage EEG decoding experiments.

import csv
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import platform
import subprocess
from time import monotonic

import numpy as np
import pandas as pd

from project_paths import CODE_ROOT
from data.storage import DATA, VERSION, write_json, digest
from data.readers import PICKS20
from .methods import BANDS, inputs, features, classical, neural, batches
from training.report import evaluate, summarize


def now():
    return datetime.now(timezone.utc).isoformat()


def log(path, msg):
    with path.open("a") as f:
        print(now(), msg, file=f)


def fingerprint(ids):
    return sha256("\n".join(ids).encode()).hexdigest()


def evaluate_fold(folder, ds, fold, cfg, info):
    start = monotonic()
    folder.mkdir(parents=True)
    ckpt = folder / "checkpoints"
    ckpt.mkdir()
    logfile = folder / "train.log"
    tables = []
    for role in ("train", "val", "test"):
        tables.append(pd.DataFrame(dict(**info, trial_id=ds.ids[getattr(fold, role)],
                                        role=role, split_seed=cfg["split_seed"])))
    pd.concat(tables).to_csv(folder / "splits.csv", index=False)

    def record(stage, epoch, tr, va, improved, elapsed, C=None, lr=None):
        row = dict(stage=stage, epoch=epoch, lr=lr, C=C, train_loss=tr.get("loss"),
                   val_loss=va.get("loss"), train_acc=tr["accuracy"], val_acc=va.get("accuracy"),
                   train_kappa=tr["cohen_kappa"], val_kappa=va.get("cohen_kappa"),
                   val_auc=va.get("auc_roc"), selection_metric="val_acc" if stage == 1 else (None if svm else "val_loss"),
                   is_best=improved, seconds=elapsed, val_used_in_train=stage == 2)
        with (folder / "epochs.csv").open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if not f.tell():
                writer.writeheader()
            writer.writerow(row)
        log(logfile, json.dumps(row, allow_nan=False))

    selected = None
    svm = cfg["model"] == "fbcsp_svm"
    train_fn = classical if svm else neural
    for stage in (1, 2):
        if stage == 1 or svm:
            view, ids, plan = inputs(ds, fold, cfg, stage, folder)
            fit = dict(fit_ids_hash=fingerprint(ds.ids[ids]), n_fit=len(ids), mean=view.mean,
                       scale=view.scale, picks=view.picks, profile=cfg["profile"], stage=stage,
                       n_aug=0 if plan is None else len(plan))
            train = features(view, ids, cfg["model"], plan)
            valid = features(view, fold.val, cfg["model"]) if stage == 1 else None
        else:
            ids, train = fold.val, valid
            fit = dict(fit, stage=2, n_aug=0)
        fit.update(optimization_ids_hash=fingerprint(ds.ids[ids]), n_optimization=len(ids))
        write_json(folder / f"fit_stage{stage}.json", fit)
        path = ckpt / ("best_stage1.pt" if stage == 1 else "final.pt")
        model, selected, stats = train_fn(train, valid, cfg, stage, selected, path, record)
        del train
        if stage == 1:
            reason = stats["stop_reason"]
            del model
    del valid
    test = features(view, fold.test, cfg["model"])
    if svm:
        scores = model.scores(model.transform(test[0]))
    else:
        scores, _ = batches(model, test, cfg)
    metrics = evaluate(folder, ds, fold.test, scores, info, "score" if svm else "p")
    n = len(fold.train)
    metrics.update(info, n_train_raw=n, n_train_aug=n if cfg["augment"] else 0,
                   n_train_total=n*(1+int(cfg["augment"])), n_val=len(fold.val),
                   n_refit_raw=len(ids), n_refit_aug=fit["n_aug"], n_test=len(fold.test),
                   best_epoch=None if svm else selected, best_C=selected if svm else None,
                   stop_reason=reason, refit_stop=stats.pop("stop_reason"),
                   test_ids_hash=fingerprint(sorted(ds.ids[fold.test])), seconds=monotonic()-start,
                   **stats)
    write_json(folder / "metrics.json", metrics)
    log(logfile, "[TEST] "+json.dumps(metrics))
    log(logfile, f"[FILES] {folder} predictions.csv roc_points.csv confusion_counts.csv")
    return metrics


def run(base, ds, model, args, *, ticket=None):
    import torch
    _, meta = ds.split_info(args.protocol, args.split_seed)
    loso = args.protocol == "LOSO"
    all_subjects = sorted(map(int, ds.index.subject.unique()))
    subjects = sorted(args.subjects or all_subjects)
    all_folds = [1] if loso else list(range(1, 6))
    folds = sorted(args.folds or all_folds)
    for chosen, allowed in [(subjects, all_subjects), (folds, all_folds)]:
        if len(set(chosen)) != len(chosen) or not set(chosen) <= set(allowed):
            raise ValueError(f"invalid selection: {chosen}")
    svm = model == "fbcsp_svm"
    if args.profile == "msvtnet" and (model in ("fbcnet", "fbcsp_svm") or ds.name == "ma2020"):
        raise ValueError("incompatible profile, use full or zscore")
    device = "cpu" if svm else args.device
    profile = args.profile
    picks = PICKS20 if profile == "msvtnet" and ds.name == "openbmi" else ds.channels
    audit = DATA / "audit" / ds.name / VERSION / f"seed{args.split_seed}" / "report.json"
    report = json.loads(audit.read_text())
    if (report["structural_checks"] != "passed" or
            report["protocols"][args.protocol]["split_hash"] != meta["split_hash"]):
        raise ValueError("stale audit, rerun data.audit")
    cfg = dict(dataset=ds.name, protocol=args.protocol, protocol_id=meta["protocol_id"],
               split_hash=meta["split_hash"], split_seed=args.split_seed, seed=args.seed,
               subjects=subjects, folds=folds, model=model, classes=len(ds.labels), profile=profile,
               augment=args.augment, device=device, data_status=report["status"],
               scope="full" if subjects == all_subjects and folds == all_folds else "subset",
               epochs=args.epochs or (500 if loso else 1500), patience=args.patience or (40 if loso else 100),
               batch=args.batch or 64,
               lr=args.lr or ((.0001 if model == "eeg_conformer" else .001)*(2 if loso else 1)),
               bands=BANDS if model in ("fbcnet", "fbcsp_svm") else None)
    if model == "st_roimamba":
        from source.coordinates import electrodes
        defaults = json.loads((CODE_ROOT/"configs/train.json").read_text())
        batch = defaults[model]["LOSO" if loso else "within_subject"]["batch"]
        cfg.update(architecture="ST-RoIMamba", xyz_m=electrodes(ds, picks),
                   batch=args.batch or (1 if device == "cpu" else batch))
    if model == "ct_mifnet":
        cfg.update(csp_per_class=4, csp_ridge=1e-6, architecture="ct_mifnet_matched_v1")
    if svm:
        cfg.update(epochs=None, lr=None, patience=None, batch=None, penalties=[.1, 1., 10.])
    key = sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+f"_s{args.seed}_{key[:10]}"
    root = base / ds.name / meta["protocol_id"] / model / run_id
    packages = {p: version(p) for p in ("torch", "numpy", "scipy", "scikit-learn", "pandas")}

    if model == "st_roimamba":
        packages.update({p: version(p) for p in ("mne", "mamba-ssm")})

    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=CODE_ROOT, text=True).strip()

    manifest = dict(schema_version=1, **cfg, run_id=run_id, config_hash=key, started=now(),
                    git_commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                    code_sha256={str(p.relative_to(CODE_ROOT)): digest(p) for d in
                                 ("models", "data", "training", "source") for p in (CODE_ROOT/d).rglob("*.py")},
                    python=platform.python_version(), packages=packages, cuda=torch.version.cuda,
                    hardware=torch.cuda.get_device_name(device) if device.startswith("cuda") else platform.machine(),
                    representation="sensor", channels=picks, labels=ds.labels, hz=ds.hz,
                    positive_class=1 if len(ds.labels) == 2 else None, window_seconds=[0, 4],
                    score_type="svc_ovr_decision" if svm else "probability",
                    training_recipe="matched_refit" if svm else "validation_finetune",
                    fit_scope=["train", "train+val" if svm else "val"],
                    index_sha256=ds.meta["index_sha256"], version=VERSION)
    status = {f"sub-{s:03}/fold-{k:02}": dict(state="pending") for s in subjects for k in folds}

    def save_status():
        write_json(root / "status.json", dict(status="completed" if all(
            v["state"] == "completed" for v in status.values()) else "incomplete", folds=status))

    if ticket is not None and ticket.exists():
        reference = json.loads(ticket.read_text())
        run_id = reference["run_id"]
        if not run_id.replace("_", "").isalnum():
            raise ValueError("invalid run identifier")
        root = root.parent / run_id
        saved = json.loads((root / "manifest.json").read_text())
        for key in ("config_hash", "index_sha256", "packages", "run_id"):
            if saved[key] != (run_id if key == "run_id" else manifest[key]):
                raise ValueError(f"resume mismatch: {key}")
        prefixes = ("data/", "models/", "training/")
        if model == "st_roimamba":
            prefixes += ("source/",)
        for key, value in saved["code_sha256"].items():
            if key.startswith(prefixes) and manifest["code_sha256"].get(key) != value:
                raise ValueError(f"resume source changed: {key}")
        manifest = saved
        status = json.loads((root / "status.json").read_text())["folds"]
        if manifest.get("status") == "completed":
            return root
        log(root / "run.log", "Resuming from first unfinished fold")
    else:
        root.mkdir(parents=True)
        write_json(root / "manifest.json", manifest)
        log(root / "run.log", json.dumps(manifest))
        save_status()
        if ticket is not None:
            write_json(ticket, dict(run_id=run_id, root=str(root)))
    print("RUN", root, flush=True)
    try:
        for sub in subjects:
            for k, fold in enumerate(ds.folds(args.protocol, sub, args.split_seed), 1):
                if k not in folds:
                    continue
                name = f"sub-{sub:03}/fold-{k:02}"
                if status[name]["state"] == "completed":
                    continue
                if (root / name).exists():
                    archive = root / "interrupted" / now() / name
                    archive.parent.mkdir(parents=True)
                    (root / name).rename(archive)
                info = dict(run_id=run_id, outer_id=sub, fold=k, seed=args.seed, model=model,
                            protocol_id=meta["protocol_id"], split_hash=meta["split_hash"],
                            data_status=cfg["data_status"])
                status[name] = dict(state="running")
                save_status()
                try:
                    results = evaluate_fold(root / name, ds, fold, cfg, info)
                except BaseException as exc:
                    status[name] = dict(state="failed", error=repr(exc))
                    log(root / "run.log", name+" "+repr(exc))
                    raise
                log(root / "run.log", "[TEST] "+json.dumps(results))
                status[name] = dict(state="completed", n_test=results["n_test"])
                save_status()
                print(name, results["accuracy"], results["cohen_kappa"], results["auc_roc"], flush=True)
    finally:
        save_status()
        people, summary = summarize(root, status, cfg)
        for person in people:
            log(root / "run.log", json.dumps(person))
        log(root / "run.log", json.dumps(summary))
        manifest.update(ended=now(), status=summary["status"])
        write_json(root / "manifest.json", manifest)
    return root
