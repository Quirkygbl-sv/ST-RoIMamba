# Verifies candidate signal matches across all EEG channels.

import numpy as np
import pandas as pd
from scipy.io import loadmat
from pathlib import Path

from .readers import require


def matching_segments(task, rest, min_samples=2):
    width = task.shape[-1]

    def keys(x):
        k = np.stack([x[:, 0], x[:, 16]], axis=-1).reshape(-1, 2)
        return np.ascontiguousarray(k).view(f"V{2*k.dtype.itemsize}").ravel()

    a, b = keys(task), keys(rest)
    _, i, j = np.intersect1d(a, b, return_indices=True)
    if len(i) == 0:
        return
    order = np.argsort(i)
    i, j = i[order], j[order]

    breaks = ((np.diff(i) != 1) | (np.diff(j) != 1) |
              (np.diff(i//width) != 0) | (np.diff(j//width) != 0))
    edges = np.r_[0, np.flatnonzero(breaks)+1, len(i)]
    for left, right in zip(edges[:-1], edges[1:]):
        n = int(right-left)
        if n < min_samples:
            continue
        t, p = divmod(int(i[left]), width)
        r, q = divmod(int(j[left]), width)
        if np.array_equal(task[t,:,p:p+n], rest[r,:,q:q+n]):
            yield t, r, p, q, n


def ma_overlaps(ds, dest):
    segments = []
    for _, group in ds.index.groupby("shard"):
        mat = loadmat(Path(ds.meta["config"]["root"]) / group.file.iloc[0])
        task = mat["task_data"].reshape(-1,62,800)
        rest = mat["rest_data"]
        tasks = group[group.source_kind == "task"]
        rests = group[group.source_kind == "rest"]
        require(len(tasks)==len(task) and len(rests)==len(rest), "Ma alignment")
        for t,r,p,q,n in matching_segments(task,rest):
            segments.append((int(group.subject.iloc[0]),tasks.index[t],rests.index[r],
                             ds.ids[tasks.index[t]],ds.ids[rests.index[r]],p,q,n))
    result = pd.DataFrame(segments, columns=["subject","task_idx","rest_idx","task_id",
                                             "rest_id","task_start","rest_start","samples"])
    result.to_csv(dest / "raw_overlap.csv", index=False)
    by_rest = result.groupby("rest_id").samples.sum()
    return result, dict(affected_subjects=int(result.subject.nunique()),
                        affected_tasks=int(result.task_idx.nunique()),
                        affected_rest=len(by_rest), full_duplicates=int((result.samples==800).sum()),
                        shared_timepoints=int(result.samples.sum()),
                        total_rest_timepoints=int(len(ds.index[ds.index.source_kind=="rest"])*800),
                        sessions=sorted(ds.index.loc[result.task_idx,"session"].unique().tolist()))
