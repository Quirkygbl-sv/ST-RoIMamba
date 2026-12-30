# Manages dataset paths and file integrity.

import csv
import hashlib
import json
from pathlib import Path
from pathlib import Path

from project_paths import CODE_ROOT, DATA_ROOT, OUTPUT_ROOT

DATA = OUTPUT_ROOT / "data"
CONFIG = json.loads((CODE_ROOT / "configs/datasets.json").read_text())
for dataset in CONFIG.values():
    dataset["root"] = str(DATA_ROOT / Path(dataset["root"]).expanduser())
VERSION = "v1"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))
