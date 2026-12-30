# Resolves data, template and output directories.

import os
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.getenv("ST_ROIMAMBA_DATA", CODE_ROOT / "datasets")).expanduser().resolve()
OUTPUT_ROOT = Path(os.getenv("ST_ROIMAMBA_OUTPUT", CODE_ROOT / "outputs")).expanduser().resolve()
TEMPLATE = Path(os.getenv("ST_ROIMAMBA_FSAVERAGE", Path.home() / "mne_data" / "MNE-fsaverage-data" / "fsaverage")).expanduser().resolve()


def output_dir(script: str | Path) -> Path:
    relative = Path(script).resolve().relative_to(CODE_ROOT)
    dest = OUTPUT_ROOT / relative.with_suffix("")
    root = OUTPUT_ROOT.resolve()
    resolved = dest.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"Invalid output path: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    return dest
