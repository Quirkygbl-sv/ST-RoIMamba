# Schedules region selection across datasets and protocols.

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from project_paths import CODE_ROOT, OUTPUT_ROOT, output_dir
from data.storage import CONFIG, write_json

BASE = OUTPUT_ROOT / "source"
MATRIX = [(d, p) for p in ("SD", "SI", "LOSO") for d in CONFIG]


def selection_file(dataset, protocol, subject, fold):
    return (BASE/"select_roi"/dataset/"v1_seed42"/"linear_a"/protocol/
            f"sub-{subject:03}"/f"fold-{fold:02}"/"selection.json")


def folds(dataset, protocol):
    for subject in range(1, CONFIG[dataset]["subjects"]+1):
        for k in range(1, 2 if protocol == "LOSO" else 6):
            yield subject, k


@contextmanager
def exclusive(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield lock


def select(folder, job, lock):
    dataset, protocol, subject = job
    name = f"{dataset}_{protocol}_{subject:03}"
    log = folder/(name+".log")
    cmd = [sys.executable, "-Bu", "-m", "source.select_roi", dataset,
           "--protocols", protocol, "--subjects", str(subject)]
    with log.open("a") as stream:
        for attempt in (1, 2):
            result = subprocess.run(cmd, cwd=CODE_ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                    pass_fds=(lock.fileno(),))
            if result.returncode == 0:
                return "completed"
            time.sleep(10)
    return "failed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=18)
    args = ap.parse_args()
    folder = output_dir(__file__)/"linear_a_seed42"
    jobs = [(d, p, s) for s in range(1, max(c["subjects"] for c in CONFIG.values())+1)
            for d, p in MATRIX if s <= CONFIG[d]["subjects"]]
    with exclusive(folder) as lock, ThreadPoolExecutor(args.workers) as pool:
        pending, active, failed = jobs.copy(), {}, []
        started = time.time()
        while True:
            for job, future in list(active.items()):
                if future.done():
                    if future.result() != "completed":
                        failed.append(job)
                    del active[job]
            for job in pending.copy():
                if len(active) >= args.workers:
                    break
                if not (BASE/"build_projection"/job[0]/"v1_seed42/manifest.json").is_file():
                    continue
                pending.remove(job)
                active[job] = pool.submit(select, folder, job, lock)
            rows = {}
            for d, p in MATRIX:
                flags = [selection_file(d,p,s,k).is_file() for s,k in folds(d,p)]
                rows[d+"_"+p] = dict(done=sum(flags), expected=len(flags))
            done = sum(r["done"] for r in rows.values())
            write_json(folder/"progress.json", dict(pid=os.getpid(), started=started, updated=time.time(),
                       done=done, jobs=rows, active=list(active), pending=len(pending), failed=failed))
            if not active and not pending:
                break
            time.sleep(20)
        if failed or done != sum(r["expected"] for r in rows.values()):
            raise RuntimeError(f"selection incomplete: {failed}")


if __name__ == "__main__":
    main()
