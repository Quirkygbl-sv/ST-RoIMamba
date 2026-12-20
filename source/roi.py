# Loads the selected regions for each fold.

import json

from data.storage import digest, read_csv
from .geometry import check
from .parcel import BASE, ParcelView


def load_selection(view, selection, run):
    m = view.meta
    check(selection.isidentifier() and run.isidentifier() and m["stage"] == "train", "selection")
    folder = (BASE / "select_roi" / view.ds.name / f"{run}_seed{m['seed']}" / selection
              / m["protocol"] / f"sub-{m['subject']:03}" / f"fold-{m['fold']:02}")
    data = json.loads((folder / "selection.json").read_text())
    check(data["run"] == run and all(data[k] == m[k] for k in
          ("dataset", "protocol", "subject", "fold", "seed", "stage")), "selection identity")
    check(data["train_ids"] == view.ds.ids[view.fold.train].tolist() and
          all(data["source"][k] == m[k] for k in (
              "projection_sha256", "atlas_sha256", "split_hash", "fit_hash",
              "data_sha256", "geometry_sha256", "method")), "stale selection")
    for name in ("ranking.csv", "k_curve.csv", "inner.json"):
        check(data["files"][name] == digest(folder / name), "selection checksum")
    ranking = read_csv(folder / "ranking.csv")
    order = [int(r["index"]) for r in ranking]
    check(sorted(order) == list(range(len(view.parcel_names))) and
          all(r["name"] == view.parcel_names[i] for i, r in zip(order, ranking)) and
          0 < data["k"] <= len(order) and order[:data["k"]] == data["selected"], "ranking")
    return data


class ROIView(ParcelView):
    def __init__(self, ds, protocol, subject, fold=1, stage="train", seed=42, run="v1",
                 selection="linear_a"):
        super().__init__(ds, protocol, subject, fold, stage, seed, run)
        train = self if stage == "train" else ParcelView(ds, protocol, subject, fold, "train", seed, run)
        check(self.parcel_names == train.parcel_names and
              self.meta["atlas_sha256"] == train.meta["atlas_sha256"], "refit atlas")
        self.selection = load_selection(train, selection, run)
        selected = self.selection["selected"]
        self.indices = list(selected)
        self.parcel_names = [self.parcel_names[i] for i in self.indices]
        self.kernel = self.kernel[self.indices]
        self.meta.update(selection=selection, selected_indices=self.indices,
                         ranking_sha256=self.selection["files"]["ranking.csv"])
