# Computes the EEG forward solution.

import argparse
import os
from tempfile import TemporaryDirectory
from pathlib import Path
from project_paths import output_dir


def main():
    root = output_dir(__file__)
    os.environ.update(MPLCONFIGDIR=str(root / ".mpl"), NUMBA_CACHE_DIR=str(root / ".numba"))
    from source.geometry import build
    from data.catalog import catalog
    from data.storage import CONFIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=CONFIG, default="ma2020")
    dataset = ap.parse_args().dataset
    target = root / dataset
    if target.exists():
        raise FileExistsError(f"Preserving existing forward: {target}")
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "model"
        folder.mkdir()
        meta = build(folder, catalog(dataset)[1]["channels"], dataset)
        folder.rename(target)
        print(target, meta)


if __name__ == "__main__":
    main()
