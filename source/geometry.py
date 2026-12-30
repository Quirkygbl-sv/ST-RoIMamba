# Builds template head geometry and sensor layouts.

from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from data.readers import BCI
from data.storage import CONFIG, digest, write_json

from project_paths import TEMPLATE

ALIASES = {"CB1": "O1h", "CB2": "O2h"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_axes(names, xyz):
    check(xyz.shape == (62, 3) and np.isfinite(xyz).all(), "invalid cap")
    check(pdist(xyz).min() > .008, "coincident channels")
    loc = dict(zip(names, xyz))
    for left, right in [("C3", "C4"), ("T7", "T8"), ("O1", "O2")]:
        check(loc[left][0] < 0 < loc[right][0], "left-right axis")
    check(loc["FPZ"][1] > loc["CZ"][1] > loc["OZ"][1], "anterior axis")
    check(loc["CZ"][2] > max(loc["T7"][2], loc["T8"][2]), "superior axis")
    check(loc["O1"][0] < loc["CB1"][0] < loc["OZ"][0] <
          loc["CB2"][0] < loc["O2"][0], "posterior electrode order")


OPENBMI = (
    "Fp1 Fp2 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 TP9 CP5 CP1 CP2 CP6 TP10 "
    "P7 P3 Pz P4 P8 PO9 O1 Oz O2 PO10 FC3 FC4 C5 C1 C2 C6 CP3 CPz CP4 P1 P2 POz FT9 "
    "FTT9h TTP7h TP7 TPP9h FT10 FTT10h TPP8h TP8 TPP10h F9 F10 AF7 AF3 AF4 AF8 PO3 PO4"
).split()


def check_template(names, xyz, dataset):
    if dataset == "ma2020":
        return check_axes(names, xyz)
    expected = {"bcic2a": BCI, "openbmi": OPENBMI}[dataset]
    check(names == expected, "unexpected EEG order or names")
    check(xyz.shape == (len(names), 3) and np.isfinite(xyz).all()
          and pdist(xyz).min() > .008, "invalid or duplicate electrodes")
    pos = dict(zip(names, xyz))
    check(pos["C3"][0] < 0 < pos["C4"][0] and
          pos["Fz"][1] > pos["Cz"][1] > pos["POz"][1], "head axes")


def ma_sphere(names):
    root = Path(CONFIG["ma2020"]["root"])
    tab = pd.read_csv(root / "task-motorimagery_channels.tsv", sep="\t")
    eeg = tab[~tab.name.isin(["M2", "HEO", "VEO"])]
    check(eeg.name.tolist() == names and eeg.name.is_unique and
          (eeg.type == "EEG").all() and (eeg.units == "microV").all(), "cap metadata")
    coords = pd.read_csv(root / "task-motorimagery_electrodes.tsv", sep="\t")
    raw = coords.set_index("name", verify_integrity=True).loc[names, ["x", "y", "z"]].values

    sphere = raw[:, [1, 0, 2]] * [-.001, .001, .001]
    check_axes(names, sphere)
    check(np.allclose(np.linalg.norm(sphere, axis=1), .085, atol=1e-5), "cap radius")
    for i, side in enumerate(["O1", "O2"], 1):
        a, b, c = [sphere[names.index(n)] for n in (side, f"CB{i}", "OZ")]
        check(np.linalg.norm((a+c)/2-b) < .003, "CB approximation invalid")

    return sphere


def cap(names, trans, dataset="ma2020"):
    montage = mne.channels.make_standard_montage("standard_1005").get_positions()
    check(montage["coord_frame"] == "mri", "expected fsaverage MRI coordinates")
    positions = montage["ch_pos"]
    lookup = {n.upper(): n for n in positions}
    mapped = [lookup[ALIASES.get(n, n).upper()] for n in names]
    mri = np.array([positions[n] for n in mapped])
    head = mne.transforms.apply_trans(mne.transforms.invert_transform(trans), mri)
    check_template(names, head, dataset)
    corr = None
    if dataset == "ma2020":
        corr = float(np.corrcoef(pdist(ma_sphere(names)), pdist(head))[0, 1])
        check(corr > .98, "template distance mismatch")
    else:
        check(mapped == names, "expected exact standard_1005 match")
    table = pd.DataFrame({"channel": names, "standard_1005": mapped})
    table[["head_x_m", "head_y_m", "head_z_m"]] = head
    table[["mri_x_m", "mri_y_m", "mri_z_m"]] = mri
    return table, corr


def info_for(table, dataset="ma2020"):
    names = table.channel.tolist()
    xyz = table[["head_x_m", "head_y_m", "head_z_m"]].values
    check_template(names, xyz, dataset)
    info = mne.create_info(names, CONFIG[dataset]["hz"], "eeg")
    info.set_montage(mne.channels.make_dig_montage(ch_pos=dict(zip(names, xyz)), coord_frame="head"))
    return info


def plot_cap(path, table, skin):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(15, 6), layout="constrained")
    head = table[["head_x_m", "head_y_m", "head_z_m"]].values * 1000
    for ax, (u, v), title in zip(fig.subplots(1, 2), [(0, 1), (1, 2)],
                                 ["Superior view (front up)", "Side view (front right)"]):
        ax.scatter(skin[:, u]*1000, skin[:, v]*1000, s=2, color=".82")
        for name, pt in zip(table.channel, head):
            if u == 1 and pt[0] > .005:
                continue
            color = "firebrick" if name in ALIASES else "navy"
            ax.scatter(pt[u], pt[v], s=8, color=color)
            ax.text(pt[u], pt[v]+1, name, ha="center", fontsize=7, color=color)
        ax.set(aspect="equal", title=title, xlabel="xy"[u]+" (mm)", ylabel="yz"[v-1]+" (mm)")
    fig.savefig(path, dpi=125)


def build(folder, names, dataset="ma2020"):
    bem_dir = TEMPLATE / "bem"
    trans_file = bem_dir / "fsaverage-trans.fif"
    bem_file = bem_dir / "fsaverage-5120-5120-5120-bem-sol.fif"
    trans = mne.read_trans(trans_file)
    table, corr = cap(names, trans, dataset)
    bem = mne.read_bem_solution(bem_file, verbose=False)
    check(np.allclose(bem["sigma"], [.3, .006, .3]), "BEM conductivity")
    skin = next(s["rr"] for s in bem["surfs"] if s["id"] == 4)
    xyz = table[["mri_x_m", "mri_y_m", "mri_z_m"]].values
    dist = cKDTree(skin).query(xyz)[0]*1000
    check(dist.max() < 10, f"check scalp fit at {names[int(dist.argmax())]}: {dist.max():.2f} mm")
    table["nearest_skin_vertex_mm"] = dist
    table.to_csv(folder / "cap.csv", index=False)
    plot_cap(folder / "alignment.png", table,
             mne.transforms.apply_trans(mne.transforms.invert_transform(trans), skin))
    src = mne.setup_source_space("fsaverage", spacing="oct5", subjects_dir=TEMPLATE.parent,
                                 add_dist=False, verbose=False)
    fwd = mne.make_forward_solution(info_for(table, dataset), trans=trans, src=src, bem=bem,
                                    meg=False, eeg=True, mindist=0., verbose=False)
    gain = fwd["sol"]["data"]
    check(fwd["sol"]["row_names"] == names and np.isfinite(gain).all()
          and gain.shape == (len(names), 3*fwd["nsource"]) and np.linalg.matrix_rank(gain) >= len(names)-1,
          "invalid lead field")
    mne.write_forward_solution(folder / f"{dataset}-fwd.fif", fwd, verbose=False)
    meta = dict(dataset=dataset, template="fsaverage", spacing="oct5", montage="standard_1005",
                aliases=ALIASES if dataset == "ma2020" else {},
                template_only=True, distance_correlation=corr, mne=mne.__version__,
                vertices=[len(h["vertno"]) for h in fwd["src"]],
                median_nearest_mm=float(np.median(dist)), max_nearest_mm=float(dist.max()),
                trans_sha256=digest(trans_file), bem_sha256=digest(bem_file),
                files={p.name: digest(p) for p in folder.iterdir() if p.is_file()})
    write_json(folder / "geometry.json", meta)
    return meta
