# Compares subject accuracies with paired Wilcoxon tests and BH correction by setting or across a table.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, rankdata

from project_paths import CODE_ROOT, output_dir


def read_runs(index, base):
    frames = []
    for method, directory in index[["method", "run_dir"]].itertuples(index=False, name=None):
        root = base / Path(directory).expanduser()
        meta = json.loads((root / "manifest.json").read_text())
        summary = json.loads((root / "summary.json").read_text())
        if summary["status"] != "completed" or meta["scope"] != "full":
            raise ValueError(f"Expected a complete full run: {root}")
        frame = pd.read_csv(root / "subject_metrics.csv")
        if sorted(frame["outer_id"]) != sorted(meta["subjects"]):
            raise ValueError(f"Subject IDs differ from the manifest: {root}")
        frames.append(frame[["outer_id", "accuracy", "n_folds"]].assign(
            dataset=meta["dataset"], protocol=meta["protocol"], method=method,
            split_hash=meta["split_hash"]))
    return pd.concat(frames, ignore_index=True)


def read_scores(path, percent):
    scores = pd.read_csv(path)
    if scores.empty:
        raise ValueError("Empty input")
    if "run_dir" in scores:
        if percent or set(scores) != {"method", "run_dir"} or scores.isna().any().any():
            raise ValueError("Run lists require method,run_dir and use fractional accuracy")
        scores = read_runs(scores, path.parent)
    required = {"dataset", "protocol", "method", "outer_id", "accuracy"}
    missing = required.difference(scores)
    if missing:
        raise ValueError(f"Missing fields: {sorted(missing)}")
    for key in ("dataset", "protocol", "method"):
        scores[key] = scores[key].fillna("").astype(str).str.strip()
        if scores[key].eq("").any():
            raise ValueError(f"Empty {key}")
    scores["dataset"] = scores["dataset"].str.lower()
    scores["protocol"] = scores["protocol"].str.upper()
    ids = pd.to_numeric(scores["outer_id"])
    if not (np.isfinite(ids) & (ids % 1 == 0)).all():
        raise ValueError("Expected integer subject IDs")
    scores["outer_id"] = ids.astype(int)
    scores["accuracy"] = pd.to_numeric(scores["accuracy"]) / (100 if percent else 1)
    if not scores["accuracy"].between(0, 1).all():
        raise ValueError("Expected accuracy in [0, 1] or [0, 100] with --percent")
    if scores.duplicated(["dataset", "protocol", "method", "outer_id"]).any():
        raise ValueError("Expected one accuracy per subject, method, dataset and protocol")
    return scores


def signed_rank(delta):
    diff = np.round(np.asarray(delta, dtype=float), 12)
    diff = diff[diff != 0]
    if not len(diff):
        return 1.0, False
    ranks = (2 * rankdata(np.abs(diff), method="average")).astype(int)
    positive = int(ranks[diff > 0].sum())
    negative = int(ranks.sum()) - positive
    probabilities = np.zeros(min(positive, negative) + 1)
    probabilities[0] = 1.0
    for rank in ranks:
        probabilities[rank:] += probabilities[:-rank]
        probabilities *= 0.5
    return min(1.0, 2 * probabilities.sum()), positive > negative


def compare(scores, reference, expected=None, per_group=None, bh_scope="setting"):
    datasets = json.loads((CODE_ROOT / "configs/datasets.json").read_text())
    rows = []
    for (dataset, protocol), group in scores.groupby(["dataset", "protocol"]):
        label = f"{dataset}/{protocol}"
        if dataset not in datasets or protocol not in {"SD", "SI", "LOSO"}:
            raise ValueError(f"Unknown setting: {label}")
        if "split_hash" in group and (group.split_hash.isna().any() or group.split_hash.nunique() != 1):
            raise ValueError(f"Inconsistent split hashes: {label}")
        folds = 1 if protocol == "LOSO" else 5
        if "n_folds" in group and not group.n_folds.eq(folds).all():
            raise ValueError(f"Expected {folds} folds per subject: {label}")
        wide = group.pivot(index="outer_id", columns="method", values="accuracy")
        if reference not in wide or len(wide.columns) < 2:
            raise ValueError(f"Expected {reference} and at least one comparator: {label}")
        if len(wide) != datasets[dataset]["subjects"] or wide.isna().any().any():
            raise ValueError(f"Expected the complete, identical set of subjects: {label}")
        methods = wide.columns.drop(reference)
        if per_group is not None and len(methods) != per_group:
            raise ValueError(f"Expected {per_group} comparisons in {label}, got {len(methods)}")
        for method in methods:
            delta = wide[reference] - wide[method]
            p, positive = signed_rank(delta)
            rows.append(dict(dataset=dataset, protocol=protocol, reference=reference,
                             method=method, n=len(delta), delta_pp=round(100 * delta.mean(), 8),
                             p_raw=p, positive=positive))
    if expected is not None and len(rows) != expected:
        raise ValueError(f"Expected {expected} comparisons, got {len(rows)}")
    table = pd.DataFrame(rows)
    if bh_scope == "table":
        table["p_bh"] = false_discovery_control(table.p_raw.to_numpy(), method="bh")
    elif bh_scope == "setting":
        groups = table.groupby(["dataset", "protocol"])["p_raw"]
        table["p_bh"] = groups.transform(lambda p: false_discovery_control(p.to_numpy(), method="bh"))
    else:
        raise ValueError(f"Unknown BH scope: {bh_scope}")
    better = table.pop("positive") & table.delta_pp.gt(0)
    table["stars"] = np.select([better & table.p_bh.lt(0.01), better & table.p_bh.lt(0.05)],
                               ["**", "*"], default="")
    return table


def main():
    parser = argparse.ArgumentParser(description="Compare paired subject accuracies using one CSV per table.")
    parser.add_argument("input", type=Path, help="Subject scores or a method,run_dir CSV")
    parser.add_argument("--reference", default="full", help="Reference method label")
    parser.add_argument("--percent", action="store_true", help="Subject scores are percentages")
    parser.add_argument("--bh-scope", choices=("setting", "table"), default="setting",
                        help="Correct within each dataset and protocol (default) or across all comparisons in the CSV")
    parser.add_argument("--expected-comparisons", type=int, help="Expected total tests in the input table")
    parser.add_argument("--per-group", type=int, help="Expected tests per dataset and protocol")
    args = parser.parse_args()
    scores = read_scores(args.input, args.percent)
    table = compare(scores, args.reference, args.expected_comparisons, args.per_group, args.bh_scope)
    suffix = "_table" if args.bh_scope == "table" else ""
    target = output_dir(__file__) / f"{args.input.stem}_wilcoxon{suffix}.csv"
    if target.resolve() == args.input.resolve():
        raise ValueError("Input and output paths must differ")
    table.to_csv(target, index=False)
    count = 1 if args.bh_scope == "table" else table.groupby(["dataset", "protocol"]).ngroups
    print(f"{len(table)} paired comparisons, BH scope={args.bh_scope}, groups={count} -> {target}")


if __name__ == "__main__":
    main()
