# Aligns electrode and parcel coordinates with signal rows.

import mne
import numpy as np

from data.storage import digest
from .geometry import TEMPLATE, cap, check
from .lcmv import load_geometry
from .parcel import BASE


def ordered(names, all_names, points):
    lookup = dict(zip(all_names, points))
    check(len(lookup) == len(all_names) == len(points) and len(set(names)) == len(names)
          and set(names) <= lookup.keys(), "missing or duplicate node in head layout")
    return np.asarray([lookup[n] for n in names], dtype=float).tolist()


def electrodes(ds, picks):
    table, _ = cap(ds.channels, mne.read_trans(TEMPLATE/"bem/fsaverage-trans.fif"), ds.name)
    return ordered(picks, table.channel.tolist(), table[["head_x_m", "head_y_m", "head_z_m"]].values)


def parcels(view, cfg):
    ds = view.ds
    root = BASE/"build_forward"/ds.name
    check(digest(root/"geometry.json") == view.meta["geometry_sha256"], "stale geometry")
    _, fwd = load_geometry(root, ds)
    path = BASE/"build_projection"/ds.name/f"{cfg['run']}_seed{cfg['split_seed']}"/"atlas.npz"
    check(digest(path) == view.meta["atlas_sha256"], "stale atlas")
    with np.load(path, allow_pickle=False) as atlas:
        points = []
        for hemi, src in zip(("lh", "rh"), fwd["src"]):
            check(src["coord_frame"] == mne.io.constants.FIFF.FIFFV_COORD_HEAD and
                  np.array_equal(src["vertno"], atlas[hemi]), "source vertex frame/order mismatch")
            points.append(src["rr"][src["vertno"]])
        vertices = np.vstack(points)
        membership = atlas["parcel_index"]
        names = atlas["names"].tolist()
        check(len(vertices) == len(membership) and len(names) == 360 and
              np.array_equal(np.unique(membership[membership >= 0]), np.arange(len(names))),
              "invalid atlas membership")
        centroids = [vertices[membership == i].mean(0) for i in range(len(names))]
    return ordered(view.parcel_names, names, centroids)
