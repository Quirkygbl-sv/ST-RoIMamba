# Checks data integrity and split boundaries.

import argparse
from collections import Counter
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from project_paths import output_dir
from data.dataset import EEGDataset
from data.overlap import ma_overlaps
from data.readers import require
from data.storage import CONFIG, VERSION, digest, write_json
from data.split import PROTOCOLS, ROLES
from data.augment import reconstruction_plan, reconstruct
from data.preprocess import SensorView


def check_signals(ds, dest):
    require(ds.meta["unit"] == "V" and ds.ids.is_unique, "unit/duplicate")
    counts = Counter()
    qc = ds.index[["trial_id", "subject", "artifact_flag"]].copy()
    qc["peak_uv"] = 0.
    qc["flat_channels"] = 0
    require(set(ds.index.shard) == set(ds.meta["shards"]), "missing signal shards")
    for name, group in ds.index.groupby("shard"):
        info = ds.meta["shards"][name]
        path = ds.folder / name
        require(digest(path) == info["sha256"], name + " checksum")
        source = Path(CONFIG[ds.name]["root"]) / info["source"]["filename"]
        stat = source.stat()
        require((stat.st_size, stat.st_mtime_ns) ==
                (info["source"]["bytes"], info["source"]["mtime_ns"]), "MAT changed")
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        require(x.dtype == np.float32 and list(x.shape) == info["shape"], name + " shape")
        require(x.shape == (len(group), len(ds.channels), ds.hz*4)
                and np.array_equal(group.offset, np.arange(len(x))), name + " offsets")
        counts.update(group.class_id)
        per_shard = []
        for i in range(0, len(x), 64):
            block = x[i:i+64]
            require(np.isfinite(block).all(), "non-finite " + name)
            maximum = np.abs(block).max(axis=(1, 2))
            require(np.all(maximum > 0), "empty signal " + name)
            per_shard.append(np.column_stack([maximum * 1e6, (np.ptp(block, axis=-1) == 0).sum(1)]))
        qc.loc[group.index, ["peak_uv", "flat_channels"]] = np.concatenate(per_shard)
    qc["flat_channels"] = qc.flat_channels.astype(int)
    qc["peak_channel_review"] = (qc.peak_uv > 500) | (qc.flat_channels > 0)
    qc.to_csv(dest / "trial_quality.csv", index=False)
    require(np.array_equal(ds.index.class_name, np.asarray(ds.labels)[ds.y]), "label names")
    require(np.all(ds.index.stop - ds.index.start == 4 * ds.index.raw_hz), "window")
    return dict(trials=len(ds), labels=ds.labels, channels=len(ds.channels), hz=ds.hz,
                shards=len(ds.meta["shards"]), trials_per_class=dict(counts),
                peak_uv_min_median_max=np.percentile(qc.peak_uv, [0, 50, 100]).tolist(),
                peak_over_500uv=int((qc.peak_uv > 500).sum()),
                any_flat_channels=int((qc.flat_channels > 0).sum()))


def check_splits(ds, protocol, seed, segments, dest):
    overlaps = []
    folder, info = ds.split_info(protocol, seed)
    require(digest(folder / "counts.csv") == info["counts_sha256"], "counts checksum")
    sizes = pd.read_csv(folder / "counts.csv").set_index(["outer_id", "fold"])
    subjects = ds.index.subject.to_numpy()
    sessions = ds.index.session.to_numpy()
    classes = len(ds.labels)
    nsub, ntrials = {"bcic2a": (9, 576), "openbmi": (54, 400), "ma2020": (25, 900)}[ds.name]
    require(len(ds) == nsub*ntrials and set(subjects) == set(range(1, nsub+1)), "subjects")
    first = "T" if ds.name == "bcic2a" else "1"
    ma = ds.name == "ma2020"
    unit_counts = Counter()
    val_subjects = {"bcic2a": 2, "openbmi": 14, "ma2020": 6}
    h = hashlib.sha256(f"{info['protocol_id']}/{seed}/{ds.meta['index_sha256']}".encode())
    for subject in range(1, nsub+1):
        mine = set(np.flatnonzero(subjects == subject))
        require(len(mine) == ntrials, "trials per subject")
        h.update(bytes.fromhex(info["files"][f"sub-{subject:03}.csv"]))
        val_seen = set()
        fixed_test = None
        for k, fold in enumerate(ds.folds(protocol, subject, seed), 1):
            if segments is not None:
                role_index = np.full(len(ds), -1)
                for number, role in enumerate(ROLES):
                    role_index[getattr(fold,role)] = number
                t = role_index[segments.task_idx.to_numpy()]
                r = role_index[segments.rest_idx.to_numpy()]
                shared = (t != r) & (t >= 0) & (r >= 0)
                overlaps.append(dict(subject=subject, fold=k, cross_role_segments=int(shared.sum()),
                                     test_vs_dev=int((shared & ((t==2)|(r==2))).sum()),
                                     train_vs_val=int((shared & (t<2) & (r<2)).sum())))
            train, val, test = [set(getattr(fold, r)) for r in ROLES]
            require(not (train & test or val & test or train & val), "leakage")
            actual = (len(train), len(val), len(test))
            require(actual == tuple(sizes.loc[(subject,k), list(ROLES)]), "summary mismatch")
            unit_counts[str(actual)] += 1
            for role in ROLES:
                ids = getattr(fold, role)
                counts = np.bincount(ds.y[ids], minlength=classes)
                require(counts.min() > 0 and counts.max()-counts.min() <= 1, "class imbalance")
            if protocol == "LOSO":
                require(test == mine and len(train | val | test) == len(ds), "LOSO coverage")
                train_sub, val_sub = set(subjects[fold.train]), set(subjects[fold.val])
                require(not train_sub & val_sub and len(val_sub) == val_subjects[ds.name],
                        "validation subject leakage")
                continue
            available = mine
            if protocol == "SD" and not ma:
                available = {i for i in mine if sessions[i] == first}
            require(train | val | test == available, "development coverage")
            expected = len(available)//4 if protocol == "SD" else (300 if ma else ntrials//2)
            require(len(test) == expected and abs(len(val) - len(train | val)/5) < 1, "fold size")
            if fixed_test is None:
                fixed_test = test
            require(test == fixed_test and not val_seen & val, "test drift or repeated validation")
            val_seen.update(val)
            if protocol == "SI":
                if ma:
                    for ids, permitted in [(fold.test, set(range(11,16))),
                                            (fold.val, {2*k-1, 2*k}),
                                            (fold.train, set(range(1,11)) - {2*k-1, 2*k})]:
                        require(set(sessions[ids]) == {str(s) for s in permitted} | {""}, "Ma sessions")
                        require(np.array_equal(sessions[ids] == "", ds.y[ids] == 2), "rest labels")
                else:
                    second = "E" if ds.name == "bcic2a" else "2"
                    require(set(sessions[fold.test]) == {second} and
                            set(sessions[np.r_[fold.train,fold.val]]) == {first}, "SI boundary")
        if protocol != "LOSO":
            require(val_seen == available - fixed_test, "missing validation trials")
    require(h.hexdigest() == info["split_hash"], "split fingerprint")
    require(len(sizes) == sum(unit_counts.values()), "extra summary rows")
    if overlaps:
        pd.DataFrame(overlaps).to_csv(dest / f"{protocol}_overlap.csv", index=False)
    return dict(cross_role_folds=sum(o["cross_role_segments"] > 0 for o in overlaps) if overlaps else None,
                protocol_id=info["protocol_id"], split_hash=h.hexdigest(),
                folds=len(sizes), counts_train_val_test=dict(unit_counts))


def check_views(ds, seed):
    subject = 24 if ds.name == "ma2020" else 1
    fold = next(ds.folds("SI", subject, seed))
    profile = "zscore" if ds.name == "ma2020" else "msvtnet"
    view = SensorView.fit(ds, fold, profile)
    batch = fold.test[:6]
    x, y = view.read(batch)
    require(np.array_equal(y, ds.y[batch]) and np.isfinite(x).all(), "view data")
    if ds.name == "openbmi":
        require(x.shape == (6, 20, 1000), "OpenBMI view")
        full, _ = ds.read(batch)
        picked, _ = ds.read(batch, picks=view.picks)
        require(np.array_equal(picked, full[:, [ds.channels.index(c) for c in view.picks]]),
                "OpenBMI picks")
    else:
        train, _ = view.read(fold.train)
        require(abs(train.mean()) < 1e-5 and abs(train.std()-1) < 1e-5, "scaler")
    plan = reconstruction_plan(ds.y, fold, seed)
    require(set(plan.flat) <= set(fold.train), "augmentation leakage")
    xx, yy = reconstruct(view, plan[:6])
    require(xx.shape == x.shape and np.array_equal(yy, ds.y[fold.train[:6]]), "S&R labels")
    return dict(profile=profile, batch_shape=list(x.shape), augmentation_sources="train_only")


def run(dataset, seed):
    ds = EEGDataset(dataset)
    dest = output_dir(__file__) / dataset / VERSION / f"seed{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "report.json", {"status": "incomplete", "seed": seed})
    report = dict(seed=seed, dataset=dataset, python=platform.python_version(),
                  packages={p:version(p) for p in ("mne","numpy","pandas","scipy","scikit-learn")},
                  index_sha256=ds.meta["index_sha256"], signals=check_signals(ds, dest))
    segments = None
    if dataset == "ma2020":
        segments, report["raw_overlap"] = ma_overlaps(ds, dest)
    report["protocols"] = {p:check_splits(ds,p,seed,segments,dest) for p in PROTOCOLS}
    report["sensor_smoke_test"] = check_views(ds,seed)
    report["structural_checks"] = "passed"
    report["status"] = ("label_conflict" if report.get("raw_overlap", {}).get("affected_rest")
                        else "passed")
    write_json(dest / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+", choices=CONFIG)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name in args.datasets:
        run(name, args.seed)
