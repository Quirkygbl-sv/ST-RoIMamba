# Fits beamformers for each split and training stage.

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from project_paths import output_dir, OUTPUT_ROOT
from data.storage import CONFIG, DATA, VERSION, digest, write_csv, write_json

GEOMETRY_ROOT = OUTPUT_ROOT / "source/build_forward"


def init(dataset):
    global ds, info, fwd, moments
    from data.dataset import EEGDataset
    from source.lcmv import load_geometry, Moments
    ds = EEGDataset(dataset)
    info, fwd = load_geometry(GEOMETRY_ROOT / dataset, ds)
    moments = Moments(ds)


def data_quality(dataset, seed, protocol, split):
    if dataset.name != "ma2020":
        return "no_rest_class"
    path = DATA / "audit" / dataset.name / VERSION / f"seed{seed}" / "report.json"
    if not path.is_file():
        return "unverified"
    report = json.loads(path.read_text())
    audited = report.get("protocols", {}).get(protocol, {})
    if (report.get("dataset") != dataset.name or report.get("seed") != seed
            or report.get("index_sha256") != dataset.meta["index_sha256"]
            or audited.get("split_hash") != split["split_hash"]):
        return "unverified"
    return report.get("status") or "unverified"


def process(job):
    import mne
    import numpy as np
    from source.lcmv import fit_indices, estimate, PARAMS, key, check
    root, subject, seed, protocols = job
    results = []
    for p in protocols:
        _, split = ds.split_info(p, seed)
        quality = data_quality(ds, seed, p, split)
        cached = {}
        for k, fold in enumerate(ds.folds(p, subject, seed), 1):
            for stage in ("train", "refit"):
                ids = fit_indices(ds, fold, p, subject, stage)
                ma_counts = {"SD": (360, 450), "SI": (320, 400), "LOSO": (10800, 14400)}
                n = len(fold.train) + (len(fold.val) if stage == "refit" else 0)
                expected = ma_counts[p][int(stage == "refit")] if ds.name == "ma2020" else n
                check(len(ids) == expected, "task count")
                fit_hash = key(ds.ids[ids])
                if fit_hash not in cached:
                    cached[fit_hash] = estimate(moments, ids, info, fwd)
                arrays, qc = cached[fit_hash]
                folder = root / p / f"sub-{subject:03}" / f"fold-{k:02}" / stage
                folder.mkdir(parents=True)
                np.savez(folder / "operator.npz", **arrays)
                (folder / "fit_ids.txt").write_text("\n".join(ds.ids[ids])+"\n")
                summary = dict(subject=subject, protocol=p, fold=k, stage=stage, fit_count=len(ids),
                               fit_hash=fit_hash, split_hash=split["split_hash"], **qc,
                               review_variance=qc["peak_variance_fraction"] > .5,
                               data_quality=quality)
                write_json(folder / "metadata.json", dict(
                    **summary, dataset=ds.name, channels=ds.channels, seed=seed, hz=ds.hz,
                    mne=mne.__version__, parameters=PARAMS, fit_kind="task", unit_in="V",
                    demean=True, average_reference=True, held_out_test_used_for_fit=False,
                    geometry_sha256=digest(GEOMETRY_ROOT / ds.name / "geometry.json"),
                    data_sha256=digest(ds.folder / "manifest.json"),
                    index_sha256=ds.meta["index_sha256"], protocol_id=split["protocol_id"],
                    operator_sha256=digest(folder / "operator.npz")))
                results.append(summary)
    print(f"sub-{subject:03} checked {len(results)} operators", flush=True)
    return results


def main():
    root = output_dir(__file__)
    os.environ.update(MPLCONFIGDIR=str(root / ".mpl"), NUMBA_CACHE_DIR=str(root / ".numba"))
    from data.catalog import catalog
    from source.geometry import check
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=CONFIG, default="ma2020")
    ap.add_argument("--subjects", nargs="+", type=int)
    ap.add_argument("--protocols", nargs="+", choices=["SD", "SI", "LOSO"], default=["SD", "SI", "LOSO"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--run", default="v1")
    args = ap.parse_args()
    check(args.run.isidentifier(), "use a simple run name")
    subjects = range(1, CONFIG[args.dataset]["subjects"] + 1)
    args.subjects = args.subjects or list(subjects)
    check(len(set(args.subjects)) == len(args.subjects) and set(args.subjects) <= set(subjects)
          and len(set(args.protocols)) == len(args.protocols), "subject/protocol list")
    target = root / args.dataset / f"{args.run}_seed{args.seed}"
    if target.exists():
        raise FileExistsError(f"Choose a new --run to preserve {target}")
    folder, meta, _ = catalog(args.dataset)
    for shard, recorded in meta["shards"].items():
        check(digest(folder / shard) == recorded["sha256"], "EEG checksum")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp) / "data"
        jobs = [(work, s, args.seed, args.protocols) for s in args.subjects]
        with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.dataset,)) as pool:
            results = [r for group in pool.map(process, jobs) for r in group]
        write_csv(work / "summary.csv", results)
        write_json(work / "run.json", dict(**vars(args), count=len(results),
                   fits=len({r["fit_hash"] for r in results}), status=results[0]["data_quality"],
                   summary_sha256=digest(work / "summary.csv")))
        work.rename(target)
    print(target, (target / "run.json").read_text())


if __name__ == "__main__":
    main()
