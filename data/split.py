# Defines SD, SI and LOSO splits.

from dataclasses import dataclass
from math import ceil

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from data.readers import require

ROLES = ("train", "val", "test")
PROTOCOLS = ("SD", "SI", "LOSO")


def protocol_id(dataset, protocol):
    if protocol == "LOSO":
        return "LOSO_subject"
    if dataset == "ma2020":
        return {"SD": "SD_pooled", "SI": "SI_task10_5_rest_holdout"}[protocol]
    return {"SD": "SD_first_session", "SI": "SI_first_to_second"}[protocol]


@dataclass(frozen=True)
class Fold:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def check(self, labels):
        all_ids = np.concatenate([self.train, self.val, self.test])
        require(np.unique(all_ids).size == all_ids.size, "overlapping or repeated trials")
        for role in ROLES:
            ids = getattr(self, role)
            require(np.array_equal(np.unique(labels[ids]), np.unique(labels)),
                    f"missing class in {role}")


def ma_session_folds(idx, sessions, rng):

    rest = rng.permutation(idx[sessions[idx] == ""])
    tasks = idx[sessions[idx] != ""]
    numbers = sessions[tasks].astype(int)
    require(len(rest) == 300 and len(tasks) == 600, "Ma trial counts")
    dev = np.r_[tasks[numbers <= 10], rest[:200]]
    test = np.r_[tasks[numbers > 10], rest[200:]]
    for k in range(5):
        val = np.r_[tasks[(numbers-1)//2 == k], rest[40*k:40*(k+1)]]
        yield Fold(np.setdiff1d(dev, val), val, test)


def make_folds(dataset, index, protocol, subject, seed=42):
    subjects = index["subject"].to_numpy(dtype=int)
    sessions = index["session"].to_numpy(dtype=str)
    labels = index["class_id"].to_numpy(dtype=int)
    mine = np.flatnonzero(subjects == subject)
    require(len(mine) > 0, "unknown subject")
    rng = np.random.default_rng(np.random.SeedSequence([seed, subject]))
    if protocol == "LOSO":
        others = np.setdiff1d(np.unique(subjects), [subject])
        val_people = rng.permutation(others)[:ceil(len(others)/4)]
        is_val = np.isin(subjects, val_people)
        yield Fold(np.flatnonzero(~is_val & (subjects != subject)), np.flatnonzero(is_val), mine)
        return
    first = "T" if dataset == "bcic2a" else "1"
    initial = mine[sessions[mine] == first]
    if protocol == "SD":
        pool = mine if dataset == "ma2020" else initial
        dev, test = train_test_split(pool, stratify=labels[pool], test_size=.25, random_state=seed)
    elif protocol == "SI":
        if dataset == "ma2020":
            yield from ma_session_folds(mine, sessions, rng)
            return
        dev, test = initial, mine[sessions[mine] != first]
    else:
        raise ValueError(protocol)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for train, val in skf.split(dev, labels[dev]):
        yield Fold(dev[train], dev[val], test)
