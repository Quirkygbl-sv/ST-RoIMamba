# Runs two-stage regional decoding experiments.

from datetime import datetime, timezone
from importlib.metadata import version
import json
from time import monotonic

import numpy as np
import pandas as pd

from project_paths import CODE_ROOT
from data.storage import DATA, VERSION, digest, write_json
from training.sensor.methods import BANDS, batches, classical, neural
from training.report import evaluate, summarize
from source.geometry import check
from source.lcmv import key
from .methods import check_pair, inputs, open_view, transform


def now():
    return datetime.now(timezone.utc).isoformat()


def log(path, line):
    with path.open("a") as stream:
        print(now(), line, file=stream)


def configuration(ds, model, args):
    _, meta = ds.split_info(args.protocol, args.split_seed)
    audit = DATA / "audit" / ds.name / VERSION / f"seed{args.split_seed}" / "report.json"
    report = json.loads(audit.read_text())
    check(report["structural_checks"] == "passed" and
          report["protocols"][args.protocol]["split_hash"] == meta["split_hash"], "stale audit")
    loso = args.protocol == "LOSO"
    people = sorted(map(int, ds.index.subject.unique()))
    numbers = [1] if loso else list(range(1, 6))
    subjects, folds = sorted(args.subjects or people), sorted(args.folds or numbers)
    for given, all_ids in [(subjects, people), (folds, numbers)]:
        check(len(set(given)) == len(given) and set(given) <= set(all_ids), "subjects/folds")
    check(args.run.isidentifier() and args.selection.isidentifier(), "source or selection name")
    check(not (loso and args.augment), "matched LOSO does not use augmentation")
    check(not (args.stream and args.augment), "streaming does not support augmentation")
    check(0 <= args.seed < 2**32, "model seed")
    defaults = json.loads((CODE_ROOT/"configs/train.json").read_text())
    group = "LOSO" if loso else "within_subject"
    params = dict(defaults[group], **defaults.get(model, {}).get(group, {}))
    if model == "st_roimamba" and args.device == "cpu":
        params["batch"] = 1
    for k in params:
        override = getattr(args, k)
        if override is not None:
            check(np.isfinite(override) and override > 0, k)
            params[k] = override
    svm = model == "fbcsp_svm"
    if model == "st_roimamba":
        params["architecture"] = "ST-RoIMamba"
    if model == "ct_mifnet":
        params.update(csp_per_class=4, csp_ridge=1e-6, architecture="ct_mifnet_matched_v1")
    if svm:
        params = dict(epochs=None, patience=None, batch=None, lr=None, penalties=[.1, 1., 10.],
                      rank_rtol=1e-6, csp_ridge=1e-6)
    cfg = dict(dataset=ds.name, model=model, protocol=args.protocol, protocol_id=meta["protocol_id"],
                split_hash=meta["split_hash"], split_seed=args.split_seed, seed=args.seed,
                run=args.run, representation=args.representation,
                selection=args.selection if args.representation == "roi" else None,
                data_status=report["status"], subjects=subjects, folds=folds,
                scope="full" if subjects == people and folds == numbers else "subset",
                profile="source_global_zscore", augment=args.augment,
                stream=(args.stream or (loso and model not in ("ct_mifnet", "mi_dghcl"))) and not svm, device="cpu" if svm else args.device,
                classes=len(ds.labels), labels=ds.labels, hz=ds.hz, index_sha256=ds.meta["index_sha256"],
                score_type="svc_ovr_decision" if svm else "probability",
                bands=BANDS if model in ("fbcsp_svm", "fbcnet") else None, **params)
    if model == "mi_dghcl":
        from .mi_dghcl import configure
        configure(cfg)
    return cfg


def evaluate_fold(folder, ds, cfg, subject, fold, run_id):
    start = monotonic()
    svm = cfg["model"] == "fbcsp_svm"
    first = open_view(ds, cfg, subject, fold, "train")
    second = open_view(ds, cfg, subject, fold, "refit") if svm else first
    if svm:
        check_pair(first, second)
    if cfg["model"] == "st_roimamba":
        from source.coordinates import parcels
        cfg = dict(cfg, xyz_m=parcels(first, cfg))
    split = first.fold
    check(first.meta["split_hash"] == cfg["split_hash"], "mismatched split")
    info = dict(run_id=run_id, outer_id=subject, fold=fold, seed=cfg["seed"], model=cfg["model"],
                protocol_id=cfg["protocol_id"], split_hash=cfg["split_hash"],
                data_status=cfg["data_status"], representation=cfg["representation"],
                n_regions=len(first.parcel_names))
    ckpt = folder / "checkpoints"
    ckpt.mkdir(parents=True)
    pd.concat([pd.DataFrame(dict(trial_id=ds.ids[getattr(split, role)], role=role,
                                 split_seed=cfg["split_seed"], **info))
               for role in ("train", "val", "test")]).to_csv(folder/"splits.csv", index=False)
    logfile = folder / "train.log"

    def record(stage, epoch, tr, va, improved, elapsed, C=None, lr=None):
        row = dict(stage=stage, epoch=epoch, lr=lr, C=C, train_loss=tr.get("loss"),
                   val_loss=va.get("loss"), train_acc=tr["accuracy"], val_acc=va.get("accuracy"),
                   train_kappa=tr["cohen_kappa"], val_kappa=va.get("cohen_kappa"),
                   val_auc=va.get("auc_roc"), is_best=improved, seconds=elapsed,
                   selection_metric="val_acc" if stage == 1 else (None if svm else "val_loss"),
                   val_used_in_train=stage == 2)
        if cfg["model"] == "mi_dghcl":
            row.update({name: tr[name] for name in ("classification", "alignment", "hyperbolic")})
        path = folder/"epochs.csv"
        pd.DataFrame([row]).to_csv(path, mode="a", index=False, header=not path.exists())
        log(logfile, json.dumps(row, allow_nan=False))

    trainer = classical if svm else neural
    if cfg["model"] == "mi_dghcl":
        from .mi_dghcl import train_region
        trainer = train_region
    selected = None
    for stage, view in enumerate((first, second), 1):
        if stage == 1 or svm:
            data, ids, plan, fit = inputs(view, cfg, stage, folder)
            if cfg["model"] == "st_roimamba":
                fit["xyz_m"] = cfg["xyz_m"]
            train = transform(data, ids, cfg, plan)
            valid = transform(data, split.val, cfg) if stage == 1 else None
        else:
            ids, train = split.val, valid
            fit = dict(fit, stage=2, n_aug=0)
        fit.update(optimization_ids_hash=key(ds.ids[ids]), n_optimization=len(ids))
        write_json(folder / f"fit_stage{stage}.json", fit)
        path = ckpt / ("best_stage1.pt" if stage == 1 else "final.pt")
        model, selected, stats = trainer(train, valid, cfg, stage, selected, path, record)
        del train
        if stage == 1:
            reason, n_aug = stats["stop_reason"], fit["n_aug"]
            del model
    del valid

    test = transform(data, split.test, cfg)
    scores = model.scores(model.transform(test[0])) if svm else batches(model, test, cfg)[0]
    metrics = evaluate(folder, ds, split.test, scores, info, "score" if svm else "p")
    metrics["n_predicted_classes"] = int(np.unique(scores.argmax(1)).size)
    metrics.update(info, n_train_raw=len(split.train), n_train_aug=n_aug,
                   n_train_total=len(split.train)+n_aug, n_val=len(split.val), n_test=len(split.test),
                   n_refit_raw=len(ids), n_refit_aug=fit["n_aug"], best_C=selected if svm else None,
                   best_epoch=None if svm else selected, refit_stop=stats.pop("stop_reason"),
                   stop_reason=reason, test_ids_hash=key(sorted(ds.ids[split.test])),
                   seconds=monotonic()-start, **stats)
    write_json(folder/"metrics.json", metrics)
    log(logfile, "[TEST] "+json.dumps(metrics))
    return metrics


def setup(base, ds, model, args, run_id=None):
    import subprocess
    cfg = configuration(ds, model, args)
    run_id = run_id or now().replace(":", "").replace("+0000", "Z")+f"_s{args.seed}"
    root = base/ds.name/cfg["protocol_id"]/args.representation/model/run_id
    packages = ["torch", "numpy", "mne", "scipy", "scikit-learn", "pandas"]
    if model in ("st_roimamba", "mi_dghcl"):
        packages.append("mamba-ssm")
    manifest = dict(**cfg, run_id=run_id, started=now(),
                    training_recipe="matched_refit" if model == "fbcsp_svm" else "validation_finetune",
                    fit_scope=["train", "train+val" if model == "fbcsp_svm" else "val"],
                    packages={p: version(p) for p in packages},
                    git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                       cwd=CODE_ROOT, text=True).strip(),
                    code_sha256={str(p.relative_to(CODE_ROOT)): digest(p)
                                 for d in ("models", "data", "training", "source", "configs")
                                 for p in (CODE_ROOT/d).rglob("*") if p.suffix in (".py", ".json")})
    jobs = {f"sub-{s:03}/fold-{k:02}": (s, k) for s in cfg["subjects"] for k in cfg["folds"]}
    return root, manifest, jobs


def run(base, ds, model, args):
    root, manifest, jobs = setup(base, ds, model, args)
    run_id = manifest["run_id"]
    cfg = manifest
    status = {name: dict(state="pending") for name in jobs}
    root.mkdir(parents=True)
    write_json(root/"manifest.json", manifest)
    print("RUN", root, flush=True)
    try:
        for name, (subject, fold) in jobs.items():
            status[name] = dict(state="running")
            write_json(root/"status.json", dict(status="incomplete", folds=status))
            try:
                results = evaluate_fold(root/name, ds, cfg, subject, fold, run_id)
            except BaseException as exc:
                status[name] = dict(state="failed", error=repr(exc))
                log(root/"run.log", name+" "+repr(exc))
                raise
            status[name] = dict(state="completed", n_test=results["n_test"])
            log(root/"run.log", "[TEST] "+json.dumps(results))
            print(name, results["accuracy"], results["cohen_kappa"], results["auc_roc"], flush=True)
    finally:
        _, summary = summarize(root, status, cfg)
        write_json(root/"status.json", dict(status=summary["status"], folds=status))
        manifest.update(ended=now(), status=summary["status"])
        write_json(root/"manifest.json", manifest)
        log(root/"run.log", json.dumps(summary))
    return root
