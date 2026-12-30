# Saves reproducible trial splits.

import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from project_paths import output_dir
from data.storage import CONFIG, VERSION, digest, write_json
from data.catalog import catalog
from data.readers import require
from data.split import PROTOCOLS, ROLES, make_folds, protocol_id


def build(dataset, protocol, seed):
    _, meta, index = catalog(dataset)
    pid = protocol_id(dataset, protocol)
    root = output_dir(__file__) / dataset / pid
    root.mkdir(parents=True, exist_ok=True)
    summary = dict(dataset=dataset, protocol=protocol, protocol_id=pid,
                   seed=seed, version=VERSION, index_sha256=meta["index_sha256"], files={})
    h = hashlib.sha256(f"{pid}/{seed}/{meta['index_sha256']}".encode())
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        counts = []
        for sub in range(1, CONFIG[dataset]["subjects"]+1):
            parts = []
            for k, fold in enumerate(make_folds(dataset, index, protocol, sub, seed), 1):
                fold.check(index.class_id.to_numpy())
                record = {"outer_id": sub, "fold": k}
                for role in ROLES:
                    ids = getattr(fold, role)
                    record[role] = len(ids)
                    parts.append(pd.DataFrame(dict(outer_id=sub, fold=k, role=role,
                                                 trial_id=index.trial_id.to_numpy()[ids])))
                counts.append(record)
            path = stage / f"sub-{sub:03}.csv"
            pd.concat(parts, ignore_index=True).to_csv(path, index=False)
            summary["files"][path.name] = digest(path)
            h.update(bytes.fromhex(summary["files"][path.name]))
        summary["split_hash"] = h.hexdigest()
        count_path = stage / "counts.csv"
        pd.DataFrame(counts).to_csv(count_path, index=False)
        summary["counts_sha256"] = digest(count_path)
        write_json(stage / "manifest.json", summary)
        final = root / summary["split_hash"][:16]
        if final.exists():
            for p in stage.iterdir():
                require(digest(p) == digest(final / p.name), f"existing split differs: {p.name}")
        else:
            stage.rename(final)
    write_json(root / f"{VERSION}_seed{seed}.json", {"split_hash": summary["split_hash"]})
    print("READY", final, len(counts), "folds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+", choices=CONFIG)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name in args.datasets:
        for protocol in PROTOCOLS:
            build(name, protocol, args.seed)
