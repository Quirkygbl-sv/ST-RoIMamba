# Combines beamforming and signed parcel averaging.

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import mne
import numpy as np

from project_paths import output_dir
from data.dataset import EEGDataset
from data.storage import CONFIG, digest, read_csv, write_csv, write_json
from source.atlas import hcp_atlas, projection
from source.geometry import check, TEMPLATE
from source.lcmv import load_geometry, SourceView, prepare
from source.parcel import BASE, METHOD


def save_atlas(folder, a):
    np.savez(folder / "atlas.npz", lh=a.vertices[0], rh=a.vertices[1], normals=a.normals,
             parcel_index=a.membership, normal_flip=a.flips, names=np.asarray(a.names))
    write_csv(folder / "parcels.csv", [
        dict(index=i, name=l.name, hemi=l.hemi, n_vertices=int(a.counts[i]),
             n_normal_flips=int(np.sum((a.membership == i) & (a.flips == -1))))
        for i, l in enumerate(a.labels)])


def build_one(folder, source, view, a, lead):
    m = view.meta
    with np.load(source / "operator.npz", allow_pickle=False) as z:
        orientation = z["orientation"]
    gain = np.einsum("cvi,vi,vc->v", lead, orientation, view.kernel)
    check(np.all(gain > 0), "orientation and kernel polarity mismatch")
    matrix, signs, dots = projection(a, view.vertices, orientation, view.kernel)

    pos = view.ds.ids.get_indexer(view.fit_ids[:1])
    x = prepare(view.ds.read(pos)[0])[0]
    separate = a.matrix(signs) @ (view.kernel @ x)
    error = float(np.linalg.norm(matrix @ x - separate) / np.linalg.norm(separate))
    check(error < 1e-10, "projection parity failed")
    dest = folder / "operators" / (m["operator_sha256"] + ".npz")
    np.savez(dest, kernel=matrix, signs=signs, normal_cosine=dots)
    used = dots[a.membership >= 0]
    return dict(projection_sha256=digest(dest), relative_error=error,
                local_flips=int(sum(used < 0)), near_tangent=int(sum(abs(used) < .05)),
                final_flips=int(sum(signs < 0)))


def build(folder, root, seed, dataset):
    geometry = BASE / "build_forward" / dataset
    ds = EEGDataset(dataset)
    _, fwd = load_geometry(geometry, ds)
    a = hcp_atlas(fwd)
    save_atlas(folder, a)
    lead = fwd["sol"]["data"].reshape(len(ds.channels), -1, 3)
    geometry_hash = digest(geometry / "geometry.json")
    info = json.loads((root / "run.json").read_text())
    check(info["seed"] == seed and digest(root / "summary.csv") == info["summary_sha256"],
          "LCMV run checksum")
    (folder / "operators").mkdir()
    cache, rows, seen = {}, [], set()
    for r in read_csv(root / "summary.csv"):
        p, s, k, stage = r["protocol"], int(r["subject"]), int(r["fold"]), r["stage"]
        ident = (p, s, k, stage)
        check(ident not in seen, "duplicate source record")
        seen.add(ident)
        view = SourceView(ds, root, p, s, k, stage, seed)
        m = view.meta
        check(m["geometry_sha256"] == geometry_hash and m["parameters"]["pick_ori"] == "max-power"
              and all(np.array_equal(x, y) for x, y in zip(a.vertices, view.vertices))
              and all(r[key] == m[key] for key in ["fit_hash", "split_hash"]), "source metadata")
        sha = m["operator_sha256"]
        if sha not in cache:
            source = root / p / f"sub-{s:03}" / f"fold-{k:02}" / stage
            cache[sha] = build_one(folder, source, view, a, lead)
        rows.append(dict(protocol=p, subject=s, fold=k, stage=stage, operator_sha256=sha,
                         fit_hash=m["fit_hash"], split_hash=m["split_hash"],
                         data_quality=m["data_quality"], review_variance=m["review_variance"],
                         **cache[sha]))
    check(len(rows) == info["count"] > 0, "incomplete source run")
    write_csv(folder / "summary.csv", rows)
    endpoints = np.cumsum([0] + [len(v) for v in a.vertices])
    missing = [int(sum(a.membership[i:j] < 0)) for i, j in zip(endpoints, endpoints[1:])]
    meta = dict(dataset=dataset, method=METHOD, atlas="HCPMMP1", mne=mne.__version__, seed=seed,
                geometry_sha256=geometry_hash, source_summary_sha256=info["summary_sha256"],
                annotations={h: digest(TEMPLATE / "label" / f"{h}.HCPMMP1.annot") for h in ("lh","rh")},
                files={name: digest(folder / name) for name in ("atlas.npz","parcels.csv","summary.csv")},
                parcels=len(a.labels), mapped=int(sum(a.counts)), excluded_lh_rh=missing,
                records=len(rows), operators=len(cache), max_error=max(r["relative_error"] for r in rows))
    write_json(folder / "manifest.json", meta)
    print(meta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=CONFIG, default="ma2020")
    parser.add_argument("--run", default="v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    check(args.run.isidentifier(), "invalid run")
    name = f"{args.run}_seed{args.seed}"
    root = BASE / "fit_lcmv" / args.dataset / name
    target = output_dir(__file__) / args.dataset / name
    if target.exists():
        raise FileExistsError(f"Preserving {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        folder = Path(temp) / "projection"
        folder.mkdir()
        build(folder, root, args.seed, args.dataset)
        folder.rename(target)
    print(target)


if __name__ == "__main__":
    main()
