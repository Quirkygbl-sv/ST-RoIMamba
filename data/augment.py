# Reconstructs training trials from same-class segments.

import numpy as np
from data.readers import require


def reconstruction_plan(labels, fold, seed, *, refit=False, segments=8):
    require(segments > 0, "segments")
    ids = np.r_[fold.train, fold.val] if refit else fold.train
    require(not np.intersect1d(ids, fold.test).size, "test trials in plan")
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    plan = np.empty((len(ids), segments), dtype=np.int64)
    for y in np.unique(labels[ids]):
        mask = labels[ids] == y
        plan[mask] = rng.choice(ids[mask], size=(mask.sum(), segments))
    return plan


def reconstruct(view, plan):
    segments = plan.shape[1]
    total = view.dataset.hz*4
    require(segments > 0 and total % segments == 0, "invalid segment width")
    labels = view.dataset.y[plan]
    require(np.all(labels == labels[:, :1]), "mixed labels")
    width = total // segments
    x = np.empty((len(plan), len(view.picks), total), dtype=np.float32)
    for j in range(segments):
        sample, _ = view.read(plan[:, j])
        span = slice(j*width, (j+1)*width)
        x[:, :, span] = sample[:, :, span]
    return x, labels[:, 0]
