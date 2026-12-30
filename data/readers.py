# Reads raw EEG recordings and labels.

from pathlib import Path

import numpy as np
from scipy.io import loadmat

BCI = "Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4 P1 Pz P2 POz".split()
PICKS20 = "FC5 FC3 FC1 FC2 FC4 FC6 C5 C3 C1 Cz C2 C4 C6 CP5 CP3 CP1 CPz CP2 CP4 CP6".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def recordings(dataset, cfg):
    root = Path(cfg["root"])
    for subject in range(1, cfg["subjects"] + 1):
        if dataset == "ma2020":
            sub = f"sub-{subject:03}"
            yield subject, "all", root / sub / "eeg" / f"{sub}_task-motorimagery_eeg.mat"
        elif dataset == "bcic2a":
            for session in ("T", "E"):
                yield subject, session, root / f"A{subject:02}{session}.mat"
        else:
            for day in (1, 2):
                yield subject, str(day), root / f"sess{day:02}_subj{subject:02}_EEG_MI.mat"


def row(session, run, trial, label, start, raw_hz, artifact="", kind="task"):
    return dict(session=session, run=run, trial=trial, source_kind=kind,
                raw_label=int(label) + 1 if kind == "task" else "",
                class_id=int(label), start=int(start), stop=int(start + 4 * raw_hz),
                raw_hz=raw_hz, artifact_flag=artifact)


def bcic2a(path, session):
    rows, epochs = [], []
    for run, r in enumerate(loadmat(path, simplify_cells=True)["data"], 1):
        if not np.size(r.get("y", [])):
            continue
        require(r["fs"] == 250 and r["X"].shape[1] == 25, "2a recording")
        require(len(r["trial"]) == len(r["y"]) == len(r["artifacts"]) == 48, "2a run")
        for j, (onset, y, artifact) in enumerate(zip(r["trial"], r["y"], r["artifacts"])):
            start = int(onset) - 1 + 500
            require(0 <= start <= len(r["X"]) - 1000, "2a boundary")
            epochs.append(r["X"][start:start+1000, :22].T)
            rows.append(row(session, run, j, int(y)-1, start, 250, int(artifact)))
    return np.stack(epochs), rows, BCI


def openbmi(path, session):
    import mne

    data = loadmat(path, simplify_cells=True)
    epochs, rows, names = [], [], None
    for run in ("train", "test"):
        r = data["EEG_MI_" + run]
        channels = [str(s) for s in r["chan"]]
        require(len(set(channels)) == 62 and set(PICKS20) <= set(channels), "OpenBMI montage")
        require(names is None or names == channels, "OpenBMI channel order")
        names = channels
        t, y = r["t"].astype(int), r["y_dec"].astype(int)
        require(r["fs"] == 1000 and len(t) == len(y) == 100, "OpenBMI run")
        require(np.bincount(y).tolist() == [0, 50, 50], "OpenBMI class balance")
        require(np.all(np.where(y == 1, "right", "left") == r["y_class"]), "OpenBMI labels")
        require(np.all(np.diff(t) >= 4000) and t[0] >= 0 and t[-1]+4000 <= len(r["x"]),
                "OpenBMI event boundaries")

        require(np.allclose(r["x"][t, 0], r["smt"][0, :, 0]), "OpenBMI smt alignment")
        info = mne.create_info(names + ["STI 014"], 1000, ["eeg"]*62 + ["stim"])
        buf = np.zeros((63, len(r["x"])), dtype=float)
        buf[:62] = r["x"].T * 1e-6
        buf[62, t] = y
        raw = mne.io.RawArray(buf, info, verbose=False)
        raw.resample(250, n_jobs=1, verbose=False)
        events = mne.find_events(raw, verbose=False)
        require(np.array_equal(events[:, 2], y), "OpenBMI lost events")
        for j, (start, _, label) in enumerate(events):
            require(start + 1000 <= raw.n_times, "OpenBMI short trial")
            epochs.append(raw.get_data(picks="eeg", start=start, stop=start+1000) * 1e6)
            rows.append(row(session, run, j, label-1, t[j], 1000))
        del raw, buf
    return np.stack(epochs), rows, names


def ma2020(path, session):
    import csv
    cfg = path.parents[2] / "task-motorimagery_channels.tsv"
    with cfg.open() as f:
        names = [c["name"] for c in csv.DictReader(f, delimiter="\t")
                 if c["name"] not in {"HEO", "VEO", "M2"}]
    d = loadmat(path)
    task, rest, labels = d["task_data"], d["rest_data"], d["task_label"]
    require(task.shape == (15, 40, 62, 800) and rest.shape == (300, 62, 800), "Ma EEG")
    require(labels.shape == (15, 40) and all(np.all((labels == y).sum(1) == 20)
                                            for y in (1, 2)), "Ma labels")
    rows = [row(s+1, "task", j, int(labels[s, j])-1, 0, 200)
            for s in range(15) for j in range(40)]
    rows += [row("", "rest", j, 2, 0, 200, kind="rest") for j in range(300)]
    return np.concatenate((task.reshape(600, 62, 800), rest)), rows, names


READ = {"bcic2a": bcic2a, "openbmi": openbmi, "ma2020": ma2020}
