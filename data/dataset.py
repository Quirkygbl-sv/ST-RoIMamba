# Loads EEG trials by identifier and fold.

import json
import warnings

import numpy as np
import pandas as pd

from .catalog import catalog
from .readers import require
from .storage import DATA, VERSION, digest
from data.split import Fold, ROLES, protocol_id


class EEGDataset:

    def __init__(self, dataset):
        self.name = dataset
        self.folder, self.meta, self.index = catalog(dataset)
        self.channels = self.meta["channels"]
        self.labels = self.meta["config"]["labels"]
        self.hz = self.meta["config"]["hz"]
        self.y = self.index.class_id.to_numpy(dtype=int)
        self.ids = pd.Index(self.index.trial_id)
        self._files = self.index.shard.to_numpy()
        self._offset = self.index.offset.to_numpy(dtype=int)
        self._maps = {}
        if dataset == "ma2020":
            warnings.warn("Ma2020 v1: task and rest share raw samples. Original splits retained "
                          "for inspection, not independent three-class evaluation. See audit.",
                          RuntimeWarning, stacklevel=2)

    def __len__(self):
        return len(self.index)

    def __getstate__(self):
        return {**vars(self), "_maps": {}}

    def read(self, ids, *, picks=None, unit="V"):
        ids = np.asarray(ids)
        require(ids.ndim == 1 and ids.dtype.kind in "iu" and np.all((0 <= ids) & (ids < len(self))),
                "expected valid integer positions")
        require(unit in ("V", "uV"), unit)
        if picks is not None:
            require(len(picks) and len(set(picks)) == len(picks), "channel selection")
            channels = np.array([self.channels.index(c) for c in picks])
        width = len(self.channels) if picks is None else len(picks)
        x = np.empty((len(ids), width, 4*self.hz), dtype=np.float32)
        files = self._files[ids]
        for file in pd.unique(files):
            if file not in self._maps:
                self._maps[file] = np.load(self.folder / file, mmap_mode="r", allow_pickle=False)
            mmap = self._maps[file]
            at = np.flatnonzero(files == file)
            pos = self._offset[ids[at]]
            if picks is None:
                x[at] = mmap[pos]
            else:
                x[at] = mmap[pos[:, None], channels]
        if unit == "uV":
            x *= 1e6
        return x, self.y[ids]

    def batches(self, ids, batch_size=64, **kwargs):
        require(batch_size > 0, "batch size")
        for start in range(0, len(ids), batch_size):
            yield self.read(ids[start:start+batch_size], **kwargs)

    def split_info(self, protocol, seed=42):
        root = DATA / "make_splits" / self.name / protocol_id(self.name, protocol)
        pointer = json.loads((root / f"{VERSION}_seed{seed}.json").read_text())
        folder = root / pointer["split_hash"][:16]
        meta = json.loads((folder / "manifest.json").read_text())
        require(meta["split_hash"] == pointer["split_hash"] and meta["seed"] == seed
                and meta["dataset"] == self.name and meta["protocol"] == protocol
                and meta["index_sha256"] == self.meta["index_sha256"], "split metadata mismatch")
        return folder, meta

    def folds(self, protocol, subject, seed=42):
        folder, info = self.split_info(protocol, seed)
        path = folder / f"sub-{subject:03}.csv"
        require(digest(path) == info["files"][path.name], "split file checksum")
        table = pd.read_csv(path)
        require((table.outer_id == subject).all() and set(table.role) == set(ROLES), "split columns")
        expected = 1 if protocol == "LOSO" else 5
        require(set(table.fold) == set(range(1, expected+1)), "fold ids")
        for _, block in table.groupby("fold", sort=True):
            pos = self.ids.get_indexer(block.trial_id)
            require(np.all(pos >= 0), "trial ID absent from index")
            split = Fold(*(pos[block.role == role] for role in ROLES))
            split.check(self.y)
            yield split
