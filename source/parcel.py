# Projects EEG trials directly onto cortical parcels.

import json

import numpy as np

from project_paths import OUTPUT_ROOT
from data.storage import digest, read_csv
from .geometry import check
from .lcmv import SourceView, prepare

BASE = OUTPUT_ROOT / "source"
GEOMETRY = BASE / "build_forward/ma2020"
METHOD = "max_power_local_polarity_mean_flip_v1"


class ParcelView:
    def __init__(self, ds, protocol, subject, fold=1, stage="train", seed=42, run="v1"):
        check(run.isidentifier(), "invalid run")
        name = f"{run}_seed{seed}"
        source = SourceView(ds, BASE / "fit_lcmv" / ds.name / name, protocol, subject,
                            fold=fold, stage=stage, seed=seed)
        root = BASE / "build_projection" / ds.name / name
        config = json.loads((root / "manifest.json").read_text())
        check(config.get("dataset", "ma2020") == ds.name and config["method"] == METHOD and config["geometry_sha256"] ==
              source.meta["geometry_sha256"] == digest(BASE / "build_forward" / ds.name / "geometry.json"),
              "projection geometry or method mismatch")
        for filename in ("summary.csv", "parcels.csv", "atlas.npz"):
            check(config["files"][filename] == digest(root / filename), "atlas checksum")
        rows = [r for r in read_csv(root / "summary.csv")
                if (r["protocol"], int(r["subject"]), int(r["fold"]), r["stage"])
                == (protocol, subject, fold, stage)]
        check(len(rows) == 1, "missing or duplicate projection")
        row = rows[0]
        check(all(row[k] == source.meta[k] for k in ("fit_hash", "split_hash", "operator_sha256")),
              "stale projection")
        path = root / "operators" / (source.meta["operator_sha256"] + ".npz")
        check(digest(path) == row["projection_sha256"], "projection checksum")
        with np.load(path, allow_pickle=False) as data:
            self.kernel = data["kernel"]
            self.signs = data["signs"]
        self.parcel_names = [r["name"] for r in read_csv(root / "parcels.csv")]
        check(self.kernel.shape == (len(self.parcel_names), len(ds.channels)) == (360, len(ds.channels))
              and np.isfinite(self.kernel).all(), "projection shape")
        self.meta = dict(source.meta, projection_sha256=row["projection_sha256"],
                         atlas_sha256=config["files"]["atlas.npz"], method=METHOD)
        self.fold, self.fit_ids, self.allowed = source.fold, source.fit_ids, source.allowed
        self.ds = ds

    def read(self, ids):
        check(np.isin(ids, self.allowed).all(), "outside split")
        x, y = self.ds.read(ids)
        out = (self.kernel @ prepare(x)).astype(np.float32)
        check(np.isfinite(out).all(), "invalid parcel signal")
        return out, y

    def batches(self, ids, batch_size=16):
        check(batch_size > 0, "batch size")
        for i in range(0, len(ids), batch_size):
            yield self.read(ids[i:i+batch_size])
