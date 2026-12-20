# Converts EEG recordings to indexed trials.

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import numpy as np

from project_paths import output_dir
from data.readers import READ, recordings, require
from data.storage import CONFIG, VERSION, digest, write_csv, write_json


def prepare(dataset, subject, session, path, folder, signature):
    cfg = CONFIG[dataset]
    key = f"sub-{subject:03}_{session}"
    target = folder / (key + ".npy")
    marker = folder / (key + ".json")
    source = dict(filename=str(path.relative_to(cfg["root"])), bytes=path.stat().st_size,
                  mtime_ns=path.stat().st_mtime_ns, signature=signature)
    if marker.exists():
        info = json.loads(marker.read_text())
        require(info["source"] == source, f"{key} changed, use a new cache version")
        if target.exists() and digest(target) == info["sha256"]:
            return info
    x, rows, channels = READ[dataset](path, session)
    n = {"bcic2a": 288, "ma2020": 900, "openbmi": 200}[dataset]
    require(x.shape == (n, cfg["channels"], 4*cfg["hz"]), "epoch dimensions")
    require(len(set(channels)) == x.shape[1], "channel names")
    counts = Counter(r["class_id"] for r in rows)
    require(counts == {i: n//len(cfg["labels"]) for i in range(len(cfg["labels"]))}, counts)
    x = np.ascontiguousarray(x, dtype=np.float32)
    x *= 1e-6
    require(np.isfinite(x).all(), "nonfinite samples")
    for offset, r in enumerate(rows):
        uid = f"{dataset}/sub-{subject:03}/{r['session'] or 'NA'}/{r['run']}/{r['trial']:04}"
        r.update(trial_id=uid, subject=subject, shard=target.name, offset=offset,
                 class_name=cfg["labels"][r["class_id"]], fs=cfg["hz"], file=source["filename"])
    tmp = target.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.save(f, x, allow_pickle=False)
    tmp.replace(target)
    info = dict(source=source, channels=channels, rows=rows, sha256=digest(target),
                shape=x.shape, peak_v=float(np.abs(x).max()))
    write_json(marker, info)
    return info


def run(dataset, workers):
    cfg = CONFIG[dataset]
    folder = output_dir(__file__) / dataset / VERSION
    folder.mkdir(parents=True, exist_ok=True)
    signature = digest(Path(READ[dataset].__code__.co_filename)) + digest(Path(__file__))
    if dataset == "ma2020":
        signature += digest(Path(cfg["root"]) / "task-motorimagery_channels.tsv")
    jobs = list(recordings(dataset, cfg))
    results, failures = {}, []
    with ProcessPoolExecutor(workers) as executor:
        tasks = {executor.submit(prepare, dataset, *job, folder, signature): i
                 for i, job in enumerate(jobs)}
        for n, task in enumerate(as_completed(tasks), 1):
            i = tasks[task]
            try:
                results[i] = task.result()
                print(dataset, n, "/", len(tasks), jobs[i][2].name, flush=True)
            except Exception as e:
                failures.append((jobs[i][2].name, repr(e)))
                print("ERROR", failures[-1], flush=True)
    require(not failures, failures)
    rows, shards = [], {}
    channels = results[0]["channels"]
    for i in range(len(results)):
        item = results[i]
        require(channels == item["channels"], f"channel order: {jobs[i][2]}")
        rows.extend(item["rows"])
        shards[item["rows"][0]["shard"]] = {k: item[k] for k in ("sha256", "shape", "source")}
    require(len(set(r["trial_id"] for r in rows)) == len(rows), "duplicate trial")
    index = folder / "trial_index.csv"
    write_csv(index, rows)
    write_json(folder / "manifest.json", dict(dataset=dataset, version=VERSION,
               config=cfg, channels=channels, unit="V", dtype="float32", trials=len(rows),
               index_sha256=digest(index), shards=shards))
    print("READY", folder, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+", choices=CONFIG)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    for name in args.datasets:
        run(name, args.workers)
