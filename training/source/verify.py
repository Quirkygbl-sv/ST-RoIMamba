# Checks regional predictions and projection metadata.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project_paths import output_dir
from data.dataset import EEGDataset
from training.sensor.methods import batches
from source.geometry import check
from source.lcmv import key
from training.source.methods import Input, build_model, check_pair, open_view, transform
from training.sensor.verify import verify as verify_metrics


def verify(root, checkpoints=False):
    cfg = json.loads((root/"manifest.json").read_text())
    check(cfg["representation"] in ("roi", "parcel"), "expected source run")
    ds = EEGDataset(cfg["dataset"])
    verify_metrics(root)
    for subject in cfg["subjects"]:
        for k in cfg["folds"]:
            folder = root/f"sub-{subject:03}"/f"fold-{k:02}"
            first = open_view(ds, cfg, subject, k, "train")
            fold = first.fold
            second, fit_ids = first, fold.train
            if cfg["training_recipe"] == "matched_refit":
                second = open_view(ds, cfg, subject, k, "refit")
                check_pair(first, second)
                fit_ids = np.r_[fold.train, fold.val]
            regional = cfg["model"] == "mi_dghcl"
            for stage, view, ids in [(1, first, fold.train), (2, second, fit_ids)]:
                fit = json.loads((folder/f"fit_stage{stage}.json").read_text())
                if regional:
                    from .mi_dghcl import restore_bank
                    data = restore_bank(view, cfg, folder, fit)
                check(fit["source"] == view.meta and fit["picks"] == view.parcel_names and
                      fit["fit_ids_hash"] == key(ds.ids[ids]) and (regional or fit["scale"] > 0), "source provenance")
            if not checkpoints:
                continue
            if not regional:
                data = Input(second, cfg["model"], fit["mean"], fit["scale"])
            if not regional and data.basis is not None:
                data.basis = np.load(folder/"basis_stage2.npy", allow_pickle=False)
            test = transform(data, fold.test, cfg)
            if cfg["model"] == "fbcsp_svm":
                import joblib
                model = joblib.load(folder/"checkpoints/final.joblib")
                scores = model.scores(model.transform(test[0]))
                prefix = "score"
            else:
                import torch
                device = cfg["device"] if torch.cuda.is_available() else "cpu"
                if cfg["model"] == "st_roimamba":
                    from source.coordinates import parcels
                    np.testing.assert_allclose(parcels(second, cfg), fit["xyz_m"])
                if regional:
                    from models.mi_dghcl_source import MIDGHCLSource
                    model = MIDGHCLSource(test[0].shape[2], cfg)
                else:
                    model = build_model(cfg["model"], *test[0].shape[2:], cfg["classes"],
                                        xyz_m=fit.get("xyz_m"))
                state = torch.load(folder/"checkpoints/final.pt", map_location="cpu", weights_only=True)
                model.load_state_dict(state["state_dict"])
                scores, _ = batches(model.to(device), test, dict(cfg, device=device))
                prefix = "p"
            table = pd.read_csv(folder/"predictions.csv", float_precision="round_trip")
            columns = [f"{prefix}_{i}" for i in range(cfg["classes"])]
            np.testing.assert_allclose(scores, table[columns].to_numpy(), rtol=1e-4, atol=1e-5)
    print("SOURCE PASS", root, "replay" if checkpoints else "metadata")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--checkpoints", action="store_true", help="only for trusted local files")
    args = parser.parse_args()
    output_dir(__file__)
    for directory in args.runs:
        verify(directory, args.checkpoints)
