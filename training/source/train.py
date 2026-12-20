# Trains decoders on parcels or selected regions.

import argparse

from project_paths import output_dir
from data.dataset import EEGDataset
from data.storage import CONFIG
from data.split import PROTOCOLS
from training.source.engine import run
from training.source.methods import MODELS


def training_options(parser):
    import torch
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--stream", action="store_true", help="compute neural inputs on demand")
    parser.add_argument("--lr", type=float)
    for name in ("batch", "epochs", "patience"):
        parser.add_argument("--"+name, type=int)


def main(argv=None):
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=CONFIG)
    parser.add_argument("protocol", choices=PROTOCOLS)
    parser.add_argument("models", nargs="+", type=lambda name: name.lower().replace("-", "_"),
                   choices=MODELS, help="Model ID, including ST-RoIMamba (st_roimamba)")
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--run", default="v1", help="LCMV and projection run")
    parser.add_argument("--representation", choices=("roi", "parcel"), default="roi")
    parser.add_argument("--selection", default="linear_a")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    training_options(parser)
    args = parser.parse_args(argv)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    ds = EEGDataset(args.dataset)
    return [run(output_dir(__file__), ds, model, args) for model in args.models]


if __name__ == "__main__":
    main()
