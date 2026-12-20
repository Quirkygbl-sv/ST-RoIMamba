# Maps cortical vertices to HCP parcels using signed averages.

from dataclasses import dataclass

import mne
import numpy as np
from scipy.sparse import csr_matrix

from .geometry import TEMPLATE, check


@dataclass
class Atlas:
    labels: list
    vertices: tuple
    normals: np.ndarray
    membership: np.ndarray
    flips: np.ndarray
    counts: np.ndarray

    @property
    def names(self):
        return [label.name for label in self.labels]

    def matrix(self, signs):
        cols = np.flatnonzero(self.membership >= 0)
        rows = self.membership[cols]
        check(signs.shape == self.membership.shape and np.isin(signs[cols], [-1, 1]).all(),
              "invalid vertex signs")
        return csr_matrix((signs[cols] / self.counts[rows], (rows, cols)),
                          shape=(len(self.labels), len(self.membership)))


def map_labels(src, labels):
    vertices = tuple(s["vertno"] for s in src)
    check(len(vertices) == 2 and all(np.all(np.diff(v) > 0) for v in vertices),
          "expected two sorted hemisphere vertex arrays")
    normals = np.vstack([s["nn"][v] for s, v in zip(src, vertices)])
    check(np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5), "surface normals")
    membership = np.full(len(normals), -1, dtype=np.int32)
    flips = np.zeros(len(normals), dtype=np.int8)
    for i, label in enumerate(labels):
        h = ("lh", "rh").index(label.hemi)
        _, local, _ = np.intersect1d(vertices[h], label.vertices, return_indices=True)
        indices = local + (len(vertices[0]) if h else 0)
        check(len(indices) > 0, f"empty parcel {label.name}")
        check(np.all(membership[indices] == -1), f"overlapping parcel {label.name}")

        flip = mne.label_sign_flip(label, src)
        check(len(flip) == len(indices) and np.isin(flip, [-1, 1]).all(), "bad normal flip")
        membership[indices] = i
        flips[indices] = flip
    counts = np.bincount(membership[membership >= 0], minlength=len(labels))
    return Atlas(labels, vertices, normals, membership, flips, counts)


def hcp_atlas(fwd):
    check(not fwd["surf_ori"] and np.allclose(
        fwd["source_nn"].reshape(-1, 3, 3), np.eye(3)), "expected Cartesian LCMV axes")
    src = fwd["src"]
    check(all(s["subject_his_id"] == "fsaverage" and
              s["coord_frame"] == mne.io.constants.FIFF.FIFFV_COORD_HEAD for s in src),
          "expected fsaverage source space in head coordinates")
    labels = mne.read_labels_from_annot("fsaverage", "HCPMMP1", subjects_dir=TEMPLATE.parent,
                                         sort=True, verbose=False)
    labels = [l for l in labels if "unknown" not in l.name.lower() and "???" not in l.name]
    check(len({l.name for l in labels}) == 360 and
          all(sum(l.hemi == h for l in labels) == 180 for h in ("lh", "rh")), "atlas size")
    return map_labels(src, labels)


def align_polarity(orientation, normals):
    check(orientation.shape == normals.shape and
          np.allclose(np.linalg.norm(orientation, axis=1), 1, atol=1e-5), "LCMV orientation")
    dots = np.einsum("ij,ij->i", orientation, normals)


    anchor = orientation[np.arange(len(dots)), np.argmax(abs(orientation), axis=1)]
    return np.sign(np.where(dots == 0, anchor, dots)).astype(np.int8), dots


def projection(atlas, vertices, orientation, kernel):
    check(len(vertices) == 2 and all(np.array_equal(a, b) for a, b in
          zip(vertices, atlas.vertices)), "source vertex order")
    check(kernel.shape[0] == len(atlas.normals) and np.isfinite(kernel).all(), "LCMV kernel")
    local, dots = align_polarity(orientation, atlas.normals)
    signs = local * atlas.flips
    matrix = atlas.matrix(signs) @ kernel
    check(np.isfinite(matrix).all() and np.all(np.linalg.norm(matrix, axis=1) > 0),
          "empty or invalid parcel filter")
    return matrix, signs, dots
