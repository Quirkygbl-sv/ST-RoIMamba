# Checks saved EEG predictions and metrics.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score, roc_curve

from data.dataset import EEGDataset
from data.readers import require


def replay(path, cfg, ds, fold, scores):
    from training.sensor.methods import features, neural_model, batches
    from data.preprocess import SensorView
    fit = json.loads((path/"fit_stage2.json").read_text())
    if cfg["model"] in ("mi_dghcl", "mi_dghcl_ce_only"):
        import torch
        from training.sensor.train_mi_dghcl import AlignedBank, model_for, predict
        device = cfg["device"] if torch.cuda.is_available() else "cpu"
        model = model_for(cfg)
        ckpt = torch.load(path/"checkpoints/final.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        if cfg["profile"] == "ea_bank":
            from data.storage import digest
            matrix = path/fit["alignment_file"]
            require(digest(matrix) == fit["sha256"], "alignment checksum")
            view = AlignedBank(ds, fold.train, matrix)
        else:
            view = SensorView(ds, tuple(fit["picks"]), False, fit["mean"], fit["scale"])
        actual, _ = predict(model.to(device), view, fold.test, dict(cfg, device=device))
        np.testing.assert_allclose(actual, scores, rtol=1e-4, atol=1e-5)
        return
    view = SensorView(ds, tuple(fit["picks"]), cfg["profile"] == "msvtnet" and ds.name == "openbmi",
                      fit["mean"], fit["scale"])
    test = features(view, fold.test, cfg["model"])
    if cfg["model"] == "fbcsp_svm":
        import joblib
        model = joblib.load(path/"checkpoints/final.joblib")
        actual = model.scores(model.transform(test[0]))
    else:
        import torch
        device = cfg["device"] if torch.cuda.is_available() else "cpu"
        model = neural_model(cfg["model"], *test[0].shape[2:], cfg["classes"], xyz_m=cfg.get("xyz_m"))
        ckpt = torch.load(path/"checkpoints/final.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        actual, _ = batches(model.to(device), test, dict(cfg, device=device))
    np.testing.assert_allclose(actual, scores, rtol=1e-4, atol=1e-5)


def verify(root, checkpoints=False):
    cfg = json.loads((root / "manifest.json").read_text())
    ds = EEGDataset(cfg["dataset"])
    meta = ds.split_info(cfg["protocol"], cfg["split_seed"])[1]
    require(meta["split_hash"] == cfg["split_hash"], "different split")
    require(cfg["status"] == "completed", "incomplete run")
    classes = range(len(ds.labels))
    prefix = "p" if cfg["score_type"] == "probability" else "score"
    people = []
    labels = ["accuracy", "cohen_kappa", "auc_roc"]
    for s in cfg["subjects"]:
        values = []
        folds = list(ds.folds(cfg["protocol"], s, cfg["split_seed"]))
        for k in cfg["folds"]:
            fold = folds[k-1]
            path = root / f"sub-{s:03}" / f"fold-{k:02}"
            pred = pd.read_csv(path / "predictions.csv", float_precision="round_trip")
            split = pd.read_csv(path / "splits.csv")
            for role in ("train", "val", "test"):
                np.testing.assert_array_equal(split.trial_id[split.role == role], ds.ids[getattr(fold, role)])
            np.testing.assert_array_equal(pred.trial_id, ds.ids[fold.test])
            np.testing.assert_array_equal(pred.y_true, ds.y[fold.test])
            scores = pred[[f"{prefix}_{i}" for i in classes]].to_numpy()
            if checkpoints:
                replay(path, cfg, ds, fold, scores)
            require(np.isfinite(scores).all(), "invalid scores")
            if prefix == "p":
                np.testing.assert_allclose(scores.sum(1), 1., atol=1e-5)
            y, p = pred.y_true.to_numpy(), scores.argmax(1)
            np.testing.assert_array_equal(pred.y_pred, p)
            metrics = json.loads((path / "metrics.json").read_text())
            matrix = confusion_matrix(y, p, labels=list(classes))
            np.testing.assert_array_equal(pd.read_csv(path / "confusion_counts.csv", index_col=0), matrix)
            np.testing.assert_allclose(pd.read_csv(path / "confusion_row_norm.csv", index_col=0),
                                       matrix/matrix.sum(axis=1, keepdims=True))
            require(matrix.sum() == metrics["n_test"], "support")
            np.testing.assert_allclose(metrics["accuracy"], matrix.trace()/len(y))
            np.testing.assert_allclose(metrics["cohen_kappa"], cohen_kappa_score(y, p))
            roc = pd.read_csv(path / "roc_points.csv", float_precision="round_trip")
            aucs = []
            for i in classes:
                r = roc[roc.class_id == i]
                aucs.append(roc_auc_score(y == i, scores[:, i]))
                points = roc_curve(y == i, scores[:, i], drop_intermediate=False)
                np.testing.assert_allclose(r[["fpr", "tpr", "threshold"]].values.T, points)
            np.testing.assert_allclose(metrics["auc_roc"], aucs[1] if len(aucs) == 2 else np.mean(aucs))
            values.append([metrics[m] for m in labels])
            stages = [(1, fold.train)]
            if cfg["training_recipe"] == "validation_finetune":
                from training.sensor.engine import fingerprint
                first, second = [json.loads((path/f"fit_stage{i}.json").read_text()) for i in (1, 2)]
                require(first["fit_ids_hash"] == second["fit_ids_hash"] == fingerprint(ds.ids[fold.train])
                        and first["optimization_ids_hash"] == fingerprint(ds.ids[fold.train])
                        and second["optimization_ids_hash"] == fingerprint(ds.ids[fold.val])
                        and second["n_aug"] == 0, "unexpected stage inputs")
                history = pd.read_csv(path/"epochs.csv", float_precision="round_trip")
                a, b = (history[history.stage == i] for i in (1, 2))
                best = a.loc[a.val_acc.idxmax()]
                require(best.epoch == metrics["best_epoch"] and best.val_loss == metrics["stage1_val_loss"]
                        and len(b) == metrics["stage2_epochs"]
                        and (b.val_loss.iloc[:-1] >= best.val_loss).all()
                        and b.val_loss.iloc[-1] == metrics["stage2_val_loss"] < best.val_loss,
                        "unexpected fine-tuning stop")
            else:
                stages.append((2, np.r_[fold.train, fold.val]))
            for stage, fit in stages:
                if cfg["augment"]:
                    parents = pd.read_csv(path / f"parents_stage{stage}.csv", header=None)
                    require(parents.shape == (len(fit), 8) and
                            np.isin(parents.values, ds.ids[fit]).all(), "augmentation source")
        people.append(np.mean(values, axis=0))
    summary = json.loads((root/"summary.json").read_text())
    for i, name in enumerate(labels):
        stats = summary["metrics"][name]
        np.testing.assert_allclose([stats["mean"], stats["std"]],
                                   [np.mean(people, axis=0)[i], np.std(people, axis=0)[i]])
    print("PASS", root, len(cfg["subjects"])*len(cfg["folds"]), "folds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--checkpoints", action="store_true", help="Replay trusted local checkpoints")
    args = parser.parse_args()
    for directory in args.runs:
        verify(directory, args.checkpoints)
