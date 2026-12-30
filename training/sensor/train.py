# Trains and evaluates EEG decoders.

import argparse

from project_paths import output_dir
from data.dataset import EEGDataset
from data.storage import CONFIG
from training.sensor.engine import run
from training.sensor.methods import MODELS


def main(argv=None, *, ticket=None):
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=CONFIG)
    p.add_argument("protocol", choices=("SD", "SI", "LOSO"))
    p.add_argument("models", nargs="+", type=lambda name: name.lower().replace("-", "_"),
                   choices=MODELS, help="Model ID, including ST-RoIMamba (st_roimamba)")
    p.add_argument("--subjects", type=int, nargs="+")
    p.add_argument("--folds", type=int, nargs="+")
    p.add_argument("--profile", choices=["full", "zscore", "msvtnet"], default="zscore")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--lr", type=float)
    for name in ("batch", "epochs", "patience"):
        p.add_argument("--"+name, type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-seed", type=int, default=42)
    args = p.parse_args(argv)
    if ticket is not None and len(args.models) != 1:
        p.error("one model per queue task")
    for value in (args.lr, args.batch, args.epochs, args.patience):
        if value is not None and value <= 0:
            p.error("training parameters must be positive")
    if args.augment and args.protocol == "LOSO":
        p.error("matched LOSO does not use augmentation")
    if args.profile == "msvtnet" and (args.dataset == "ma2020" or
                                      set(args.models) & {"fbcnet", "fbcsp_svm"}):
        p.error("use full or zscore for Ma2020 and filter-bank models")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    ds = EEGDataset(args.dataset)
    for model in args.models:
        root = run(output_dir(__file__), ds, model, args, ticket=ticket)
    return root


if __name__ == "__main__":
    main()
