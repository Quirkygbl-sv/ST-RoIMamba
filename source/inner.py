# Creates inner folds for region selection.

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold

from data.storage import DATA, VERSION
from .geometry import check


def ma_groups(ids, sessions, links, by_session):
    parent = np.arange(len(ids))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if by_session:
        for session in set(sessions) - {""}:
            rows = np.flatnonzero(sessions == session)
            parent[rows] = rows[0]
    pos = {name: i for i, name in enumerate(ids)}
    for task, rest in links:
        if task in pos and rest in pos:
            parent[find(pos[rest])] = find(pos[task])
    return np.array([find(i) for i in range(len(ids))])


def load_links():

    path = DATA / "audit" / "ma2020" / VERSION / "seed42" / "raw_overlap.csv"
    table = pd.read_csv(path, usecols=["task_id", "rest_id"])
    check(not table.empty and not table.isna().any().any(), "invalid Ma2020 overlap audit")
    return list(zip(table.task_id, table.rest_id))


def inner_splits(ds, pool, protocol, seed, links=()):
    y = ds.y[pool]
    index = ds.index.iloc[pool]
    groups = None
    if protocol == "LOSO":
        groups = index.subject.to_numpy()
    elif ds.name == "ma2020":
        groups = ma_groups(ds.ids[pool], index.session.to_numpy(), links, protocol == "SI")
    elif protocol == "SI":

        groups = index.run.to_numpy()

    if groups is None:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        partitions = list(cv.split(pool, y))
    else:
        partitions = []
        classes = np.unique(y)

        for n in range(min(5, len(np.unique(groups))), 1, -1):
            for cv in (StratifiedGroupKFold(n), GroupKFold(n)):
                pairs = list(cv.split(pool, y, groups))
                if all(np.array_equal(np.unique(y[ix]), classes) for pair in pairs for ix in pair):
                    partitions = pairs
                    break
            if partitions:
                break
    check(len(partitions) >= 2, "cannot make grouped inner folds with every class")
    seen = []
    for i, j in partitions:
        check(not np.intersect1d(pool[i], pool[j]).size, "trial overlap")
        if groups is not None:
            check(not np.intersect1d(groups[i], groups[j]).size, "group overlap")
        seen.extend(pool[j])
    check(np.array_equal(np.sort(seen), np.sort(pool)), "missing inner validation IDs")
    return [(pool[i], pool[j]) for i, j in partitions]
