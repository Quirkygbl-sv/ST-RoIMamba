# Calculates classification metrics and ROC curves.

import json
import numpy as np
import pandas as pd
from sklearn import metrics as sk

from data.storage import write_json

METRICS = ["accuracy", "cohen_kappa", "auc_roc", "balanced_accuracy", "macro_f1"]
GRID = np.linspace(0., 1., 1001)


def basic(y, scores):
    pred = scores.argmax(1)
    aucs = [sk.roc_auc_score(y == k, scores[:, k]) if 0 < (y == k).sum() < len(y) else None
            for k in range(scores.shape[1])]
    auc = aucs[1] if len(aucs) == 2 else (None if None in aucs else float(np.mean(aucs)))
    return dict(accuracy=float(sk.accuracy_score(y, pred)),
                cohen_kappa=float(sk.cohen_kappa_score(y, pred)), auc_roc=auc)


def confusion(path, values):
    pd.DataFrame(values, columns=[f"pred_{k}" for k in range(len(values))]).to_csv(
        path, index_label="true_class_id")


def evaluate(folder, ds, ids, scores, info, prefix):
    y = ds.y[ids]
    labels = np.arange(len(ds.labels))
    if scores.shape != (len(ids), len(labels)) or not np.isfinite(scores).all():
        raise ValueError("invalid test scores")
    if prefix == "p" and ((scores < 0).any() or not np.allclose(scores.sum(1), 1., atol=1e-6)):
        raise ValueError("invalid probabilities")
    pred = scores.argmax(1)
    table = ds.index.iloc[ids][["subject", "trial_id", "session", "source_kind"]].copy()
    table = table.assign(**info, split="test", stage=2, y_true=y, y_pred=pred)
    for k in labels:
        table[f"{prefix}_{k}"] = scores[:, k]
    table.to_csv(folder / "predictions.csv", index=False)
    counts = sk.confusion_matrix(y, pred, labels=labels)
    confusion(folder / "confusion_counts.csv", counts)
    confusion(folder / "confusion_row_norm.csv", counts / np.maximum(counts.sum(1, keepdims=True), 1))
    pr, rec, f1, sup = sk.precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    curves, rows, invalid = [], [], []
    for k in labels:
        auc = None
        common = dict(class_id=k, n_positive=sup[k], n_negative=len(y)-sup[k])
        if 0 < sup[k] < len(y):
            fpr, tpr, thresholds = sk.roc_curve(y == k, scores[:, k], drop_intermediate=False)
            auc = sk.auc(fpr, tpr)
            curves.append(pd.DataFrame(dict(**info, **common, scope="test", subject=info["outer_id"],
                                            fpr=fpr, tpr=tpr, threshold=thresholds, auc=auc)))
        else:
            invalid.append(f"class {k} missing positives or negatives")
        rows.append(dict(**common, class_name=ds.labels[k], support=sup[k], precision=pr[k],
                         recall=rec[k], f1=f1[k], auc_ovr=auc))
    pd.concat(curves).to_csv(folder / "roc_points.csv", index=False)
    pd.DataFrame(rows).to_csv(folder / "classes.csv", index=False)
    metrics = basic(y, scores)
    metrics.update(balanced_accuracy=float(sk.balanced_accuracy_score(y, pred)),
                   macro_f1=float(f1.mean()), invalid_reasons=invalid,
                   auc_mode="binary_positive_1" if len(labels) == 2 else "macro_ovr")
    if ds.name == "ma2020" and (y < 2).any():
        metrics["task_accuracy"] = float((pred[y < 2] == y[y < 2]).mean())
    return metrics


def curves_at_grid(folder, classes):
    rows = pd.read_csv(folder / "roc_points.csv")
    curves = []
    for k in range(classes):
        r = rows[rows.class_id == k]
        curves.append(np.interp(GRID, r.fpr, r.tpr) if len(r) else np.full(len(GRID), np.nan))
    return np.array(curves)


def summarize(root, status, cfg):
    rows, people, rocs, matrices = [], [], [], []
    for subject in cfg["subjects"]:
        folder = root / f"sub-{subject:03}"
        done = []
        for k in cfg["folds"]:
            sub = folder / f"fold-{k:02}"
            if status[str(sub.relative_to(root))]["state"] == "completed":
                done.append(sub)
                rows.append(json.loads((sub / "metrics.json").read_text()))
        if len(done) != len(cfg["folds"]):
            continue
        subset = rows[-len(done):]
        mean = {m: float(np.mean([r[m] for r in subset])) if all(r[m] is not None for r in subset)
                else None for m in METRICS}
        person = dict(outer_id=subject, n_folds=len(done), data_status=cfg["data_status"], **mean)
        people.append(person)
        write_json(folder / "subject_metrics.json", person)
        rocs.append(np.mean([curves_at_grid(f, cfg["classes"]) for f in done], axis=0))
        matrix = np.mean([pd.read_csv(f / "confusion_row_norm.csv", index_col=0).values
                          for f in done], axis=0)
        matrices.append(matrix)
        confusion(folder / "confusion_row_norm.csv", matrix)
    pd.DataFrame(rows).to_csv(root / "fold_metrics.csv", index=False)
    df = pd.DataFrame(people)
    df.to_csv(root / "subject_metrics.csv", index=False)
    stats = {}
    if people:
        for m in METRICS:
            arr = df[m].dropna().to_numpy(float)
            stats[m] = dict(n=len(arr), mean=float(arr.mean()) if len(arr) else None,
                            std=float(arr.std()) if len(arr) else None)
        confusion(root / "confusion_row_norm.csv", np.mean(matrices, axis=0))
        frames = []
        for k in range(cfg["classes"]):
            points = np.array(rocs)[:, k]
            valid = points[np.isfinite(points).all(1)]
            if len(valid):
                frames.append(pd.DataFrame(dict(class_id=k, fpr=GRID, mean_tpr=valid.mean(0),
                                                std_tpr=valid.std(0), n=len(valid))))
        if frames:
            pd.concat(frames).to_csv(root / "roc_mean.csv", index=False)
    summary = dict(status="completed" if len(rows) == len(status) else "incomplete",
                   n_completed=len(rows), n_expected=len(status), n_subjects=len(people),
                   n_subjects_expected=len(cfg["subjects"]), scope=cfg["scope"],
                   data_status=cfg["data_status"], metrics=stats)
    write_json(root / "summary.json", summary)
    return people, summary
