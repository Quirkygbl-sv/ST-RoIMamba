# Prepares EEG inputs and fits classifiers.

from time import monotonic

import joblib
import numpy as np

from models.fbcsp_svm import BANDS, FBCSP, bank
from data.augment import reconstruction_plan
from data.preprocess import SensorView

MODELS = ("ct_mifnet", "fbcsp_svm", "eegnet", "fbcnet", "eeg_conformer", "msvtnet", "st_roimamba")


def inputs(ds, fold, cfg, stage, folder):
    refit = stage == 2
    if refit and cfg["model"] != "fbcsp_svm":
        raise ValueError("neural stage two reuses the training transform")
    view = SensorView.fit(ds, fold, cfg["profile"], refit=refit)
    fit = np.r_[fold.train, fold.val] if refit else fold.train
    plan = None
    if cfg["augment"]:
        plan = reconstruction_plan(ds.y, fold, cfg["seed"]+stage, refit=refit)
        np.savetxt(folder / f"parents_stage{stage}.csv", ds.ids.to_numpy()[plan],
                   delimiter=",", fmt="%s")
    return view, fit, plan


def features(view, ids, method, plan=None):
    n = len(ids)
    t = 4*view.dataset.hz
    c = len(view.picks)
    shape = {"fbcnet": (9, c, t), "fbcsp_svm": (9, c, c)}.get(method, (1, c, t))
    result = np.empty((n*(1+int(plan is not None)), *shape), dtype=np.float32)
    y = view.dataset.y[ids]
    if plan is not None:

        if not np.isin(plan, ids).all() or not (view.dataset.y[plan] == y[:, None]).all():
            raise ValueError("invalid augmentation parents")
        raw, _ = view.read(ids)
        loc = np.full(len(view.dataset), -1)
        loc[ids] = np.arange(n)
        parts = raw.reshape(n, c, 8, t//8)
        y = np.tile(y, 2)
    for start in range(0, len(y), 32):
        end = min(start+32, len(y))
        if plan is None:
            x, _ = view.read(ids[start:end])
        else:
            x = raw[start:min(n, end)]
            if end > n:
                pos = loc[plan[max(start-n, 0):end-n]]
                extra = np.concatenate([parts[pos[:, j], :, j] for j in range(8)], axis=-1)
                x = np.concatenate([x, extra])
        dst = result[start:end]
        if method in ("fbcnet", "fbcsp_svm"):
            for j, z in enumerate(bank(x, view.dataset.hz)):
                if method == "fbcnet":
                    dst[:, j] = z
                else:
                    z -= z.mean(-1, keepdims=True)
                    cov = z @ z.transpose(0, 2, 1)
                    dst[:, j] = cov / np.maximum(cov.trace(axis1=1, axis2=2)[:, None, None], 1e-20)
        else:
            dst[:, 0] = x
    return result, y


def classical(train, valid, cfg, stage, selected, path, record):
    from training.report import basic
    start = monotonic()
    model = FBCSP()
    x, y = train
    a = model.fit(x, y, cfg["seed"])
    if stage == 1:
        b = model.transform(valid[0])
    best = -1.
    for i, penalty in enumerate([0.1, 1., 10.] if stage == 1 else [selected], 1):
        model.classify(a, y, penalty)
        tr = basic(y, model.scores(a))
        va = basic(valid[1], model.scores(b)) if stage == 1 else {}
        improved = stage == 1 and va["accuracy"] > best
        if improved:
            best, selected = va["accuracy"], penalty
        if improved or stage == 2:
            joblib.dump(model, path.with_suffix(".joblib"))
        record(stage, i, tr, va, improved, monotonic()-start, C=penalty)
        start = monotonic()
    return model, selected, dict(parameters=None, support_vectors=len(model.svm.support_),
                                 stop_reason="grid_complete" if stage == 1 else "refit")


def neural_model(name, channels, samples, classes, *, xyz_m=None):
    if name == "st_roimamba":
        from models.st_roimamba import STRoIMamba
        return STRoIMamba(channels, classes, hz=samples//4, xyz_m=xyz_m)
    if name == "ct_mifnet":
        from models.ct_mifnet import CTMIFNet
        return CTMIFNet(channels, samples, classes)
    import models as dm
    cls = {"eegnet": dm.EEGNet, "fbcnet": dm.FBCNet,
           "eeg_conformer": dm.EEGConformer, "msvtnet": dm.MSVTNet}[name]
    return cls(channels, samples, classes)


def batches(model, data, cfg, optimizer=None):
    import torch
    import torch.nn.functional as F
    x, y = data
    training = optimizer is not None
    model.train(training)
    order = np.random.permutation(len(y)) if training else np.arange(len(y))
    scores = np.empty((len(y), cfg["classes"]))
    losses = []
    with torch.set_grad_enabled(training):
        for start in range(0, len(y), cfg["batch"]):
            idx = order[start:start+cfg["batch"]]
            xb = torch.as_tensor(x[idx], device=cfg["device"])
            target = torch.as_tensor(y[idx], device=cfg["device"])
            if training:
                optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            main = out[0] if isinstance(out, tuple) else out
            loss = F.nll_loss(main, target)
            if isinstance(out, tuple):
                loss = .6*loss + .4*sum(F.nll_loss(branch, target) for branch in out[1])
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            if training:
                loss.backward()
                optimizer.step()
                if cfg["model"] == "ct_mifnet":
                    model.constrain()
            losses.append(loss.item()*len(idx))
            scores[idx] = main.detach().softmax(1).cpu().numpy()
    return scores, sum(losses)/len(y)


def neural(train, valid, cfg, stage, selected, path, record):
    import random
    import torch
    from training.report import basic
    seed = cfg["seed"]
    if cfg["model"] == "st_roimamba":
        import mamba_ssm

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    layout = {"xyz_m": cfg["xyz_m"]} if cfg["model"] == "st_roimamba" else {}
    model = neural_model(cfg["model"], *train[0].shape[2:], cfg["classes"], **layout).to(cfg["device"])
    if stage == 1 and cfg["model"] == "ct_mifnet":
        from models.ct_mifnet import spatial_filters
        raw = len(train[1])//2 if cfg["augment"] else len(train[1])
        csp = spatial_filters(train[0][:raw], train[1][:raw], cfg["classes"])
        if not torch.isfinite(csp).all() or not (csp.norm(dim=1) > 0).all():
            raise ValueError("invalid CT-MIFNet CSP")
        model.csp.copy_(csp)
        model.constrain()

    def step(optimizer):
        scores, loss = batches(model, train, cfg, optimizer)
        return dict(basic(train[1], scores), loss=loss)

    def validate():
        scores, loss = batches(model, valid, cfg)
        return dict(basic(valid[1], scores), loss=loss)

    return train_stage(model, cfg, stage, path, step, validate, record)


def train_stage(model, cfg, stage, path, step, validate, record):
    import torch
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    stats = dict(parameters=sum(p.numel() for p in model.parameters()), stop_reason="epoch_limit")
    best, selected = -1., None
    if stage == 2:
        saved = torch.load(path.with_name("best_stage1.pt"), map_location="cpu", weights_only=True)
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        selected, threshold = saved["epoch"], saved["val_loss"]
        stats.update(stage1_val_loss=threshold)
        del saved
    for epoch in range(1, cfg["epochs"]+1):
        start = monotonic()
        model.train()
        tr = step(optimizer)
        model.eval()
        with torch.no_grad():
            va = validate()
        if not np.isfinite(va["loss"]):
            raise FloatingPointError("non-finite validation loss")
        improved = va["accuracy"] > best if stage == 1 else va["loss"] < threshold
        record(stage, epoch, tr, va, improved, monotonic()-start, lr=cfg["lr"])
        if improved:
            state = dict(state_dict=model.state_dict(), epoch=epoch, val_loss=va["loss"])
            if stage == 2:
                torch.save(dict(state, stage1_epoch=selected, stage1_val_loss=threshold), path)
                stats.update(stage2_epochs=epoch, stage2_val_loss=va["loss"],
                             stop_reason="below_stage1_val_loss")
                return model, selected, stats
            best, selected = va["accuracy"], epoch
            torch.save(dict(state, optimizer=optimizer.state_dict()), path)
        if stage == 1 and epoch-selected >= cfg["patience"]:
            stats["stop_reason"] = "patience"
            break
    if stage == 2:
        raise RuntimeError(f"Stage 2 did not beat validation loss {threshold} in {epoch} epochs. Test skipped.")
    return model, selected, stats
