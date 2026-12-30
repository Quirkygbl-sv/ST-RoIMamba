# Selects regions using training data.

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import sklearn

from project_paths import output_dir
from data.dataset import EEGDataset
from data.storage import CONFIG, digest, write_csv, write_json
from data.split import PROTOCOLS
from source.atlas import hcp_atlas, projection
from source.geometry import TEMPLATE, check
from source.inner import inner_splits, load_links
from source.lcmv import Moments, estimate, key, load_geometry, task_rows
from source.parcel import BASE, ParcelView
from source.roi import load_selection
from source.selection import FEATURES, Selection, choose_k, extract, rank, score_grid


class Selector:
    def __init__(self, ds, args):
        self.ds, self.args = ds, args
        self.cfg = Selection()
        self.info, self.fwd = load_geometry(BASE / "build_forward" / ds.name, ds)
        self.atlas = hcp_atlas(self.fwd)
        self.moments = Moments(ds)
        self.links = load_links() if ds.name == "ma2020" else []
        self.audit_hash = key([f"{t},{r}" for t, r in self.links]) if self.links else None
        manifest = BASE / "build_projection" / ds.name / f"{args.run}_seed{args.seed}" / "manifest.json"
        meta = json.loads(manifest.read_text())
        for h in ("lh", "rh"):
            check(digest(TEMPLATE / "label" / f"{h}.HCPMMP1.annot") == meta["annotations"][h],
                  "annotation changed")

    def select(self, path, protocol, subject, fold):
        start = monotonic()
        ds, args, cfg = self.ds, self.args, self.cfg
        view = ParcelView(ds, protocol, subject, fold, "train", args.seed, args.run)
        check(view.parcel_names == self.atlas.names, "parcel order changed")
        pool = view.fold.train
        pairs = inner_splits(ds, pool, protocol, args.seed, self.links)
        curve, details = [], []
        for number, (train, valid) in enumerate(pairs, 1):

            fit = task_rows(ds, train)
            arrays, qc = estimate(self.moments, fit, self.info, self.fwd)
            kernel, _, _ = projection(self.atlas, (arrays["lh"], arrays["rh"]),
                                      arrays["orientation"], arrays["kernel"])
            x = extract(ds, train, kernel)
            seed = args.seed + 100*number
            order, _ = rank(x, ds.y[train], cfg, seed)
            val = extract(ds, valid, kernel)
            scores = score_grid(x, ds.y[train], val, ds.y[valid], order, cfg, seed)
            curve.append(scores)
            details.append(dict(inner=number, seed=seed, validation_ids=ds.ids[valid].tolist(),
                                training_hash=key(ds.ids[train]), lcmv_hash=key(ds.ids[fit]),
                                order=order.tolist(), macro_f1=scores, qc=qc))
            del x, val

        k, means = choose_k(curve, cfg)
        x = extract(ds, pool, view.kernel)
        order, stats = rank(x, ds.y[pool], cfg, args.seed)
        write_csv(path / "ranking.csv", [
            dict(rank=j+1, index=int(i), name=view.parcel_names[i], selected=j < k,
                 **{name: float(value[i]) for name, value in stats.items()})
            for j, i in enumerate(order)])
        write_csv(path / "k_curve.csv", [dict(k=size, mean_macro_f1=float(score))
                                        for size, score in zip(cfg.grid, means)])
        write_json(path / "inner.json", details)
        meta = dict(dataset=ds.name, protocol=protocol, subject=subject, fold=fold, stage="train",
                    seed=args.seed, run=args.run, selected=order[:k].tolist(), k=k,
                    train_ids=ds.ids[pool].tolist(), features=FEATURES, config=asdict(cfg),
                    sklearn=sklearn.__version__, overlap_hash=self.audit_hash,
                    source=view.meta, elapsed_s=monotonic()-start,
                    files={p.name: digest(p) for p in path.iterdir()})
        write_json(path / "selection.json", meta)
        print(ds.name, protocol, subject, fold, "K", k, "seconds", round(meta["elapsed_s"], 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=CONFIG)
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=PROTOCOLS)
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run", default="v1", help="source run")
    parser.add_argument("--selection", default="linear_a")
    args = parser.parse_args()
    check(args.selection.isidentifier() and args.run.isidentifier(), "run name")
    people = range(1, CONFIG[args.dataset]["subjects"]+1)
    check(set(args.subjects or people) <= set(people), "subjects")
    ds = EEGDataset(args.dataset)
    engine = Selector(ds, args)
    root = output_dir(__file__) / ds.name / f"{args.run}_seed{args.seed}" / args.selection
    for protocol in args.protocols:
        folds = range(1, 2 if protocol == "LOSO" else 6)
        check(set(args.folds or folds) <= set(folds), "folds")
        for subject in args.subjects or people:
            for fold in args.folds or folds:
                target = root / protocol / f"sub-{subject:03}" / f"fold-{fold:02}"
                if target.exists():
                    view = ParcelView(ds, protocol, subject, fold, "train", args.seed, args.run)
                    saved = load_selection(view, args.selection, args.run)
                    check(saved["config"] == json.loads(json.dumps(asdict(engine.cfg)))
                          and saved["overlap_hash"] == engine.audit_hash
                          and saved["features"] == list(FEATURES), "choose a new selection name")
                    print("verified existing", target)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=target.parent) as tmp:
                    work = Path(tmp) / "selection"
                    work.mkdir()
                    engine.select(work, protocol, subject, fold)
                    work.rename(target)


if __name__ == "__main__":
    main()
