# Checks the trial index and cached data.

import json
import pandas as pd
from data.readers import require
from data.storage import DATA, VERSION, digest


def catalog(dataset):
    folder = DATA / "prepare" / dataset / VERSION
    meta = json.loads((folder / "manifest.json").read_text())
    path = folder / "trial_index.csv"
    require(meta["dataset"] == dataset and digest(path) == meta["index_sha256"], "index mismatch")
    index = pd.read_csv(path, keep_default_na=False, dtype={"session": str, "run": str})
    require(index.trial_id.is_unique and len(index) == meta["trials"], "trial identity")
    return folder, meta, index
