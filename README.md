# ST-RoIMamba

## Overview

ST-RoIMamba decodes motor imagery from scalp EEG or cortical signals using multiscale convolutions, Mamba, and spatial self-attention. The repository supports BCIC-2A, OpenBMI, and Ma2020 under SD, SI, and LOSO protocols.

## Framework

![EEG source reconstruction, RoI selection, and ST-RoIMamba decoding](assets/framework.png)

## Repository Structure

```text
configs/           Dataset paths and training settings
data/              Preprocessing, splits, and quality checks
models/            ST-RoIMamba and baseline models
source/            Source reconstruction, parcellation, and RoI selection
training/sensor/   EEG training and evaluation
training/source/   Parcel and RoI training and evaluation
training/report.py Metrics and predictions
project_paths.py   Data, output, and template paths
```

## Installation

The environment snapshot targets Linux, Python 3.10.18, and CUDA 12.8. Run all commands from the repository root.

```bash
conda create -n st-roimamba python=3.10.18 -y
conda activate st-roimamba
python -m pip install packaging==25.0 ninja==1.13.0 setuptools==78.1.1 wheel==0.45.1
python -m pip install torch==2.10.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation -r requirements.txt
```

## Data Preparation

Place the original MATLAB files under `datasets/` or set `ST_ROIMAMBA_DATA`. Edit `configs/datasets.json` to change the subdirectories. Outputs go to `outputs/` unless `ST_ROIMAMBA_OUTPUT` is set.

```text
datasets/
├── bciciv2a/A01T.mat
├── DPEEG-openbmi_mi-data/sess01_subj01_EEG_MI.mat
└── HeHuiguang/
    ├── task-motorimagery_channels.tsv
    ├── task-motorimagery_electrodes.tsv
    └── sub-001/eeg/sub-001_task-motorimagery_eeg.mat
```

```bash
python -m data.prepare bcic2a openbmi ma2020
python -m data.make_splits bcic2a openbmi ma2020
python -m data.audit bcic2a openbmi ma2020
```

Use only the dataset IDs you need. Ma2020 task and rest trials share raw samples in the audited files. Check the audit report before interpreting three-class results.

## Source Reconstruction and RoI Selection

Set `ST_ROIMAMBA_FSAVERAGE` to the MNE `fsaverage` directory. ST-RoIMamba also uses its head transform for scalp EEG. For source decoding, include the BEM files and both hemispheres' `HCPMMP1` annotations.

The following example fits LCMV beamformers, computes sign-aligned parcel averages, and selects RoIs on each training fold.

```bash
python -m source.build_forward --dataset bcic2a
python -m source.fit_lcmv --dataset bcic2a
python -m source.build_projection --dataset bcic2a
python -m source.select_roi bcic2a
```

## Training and Evaluation

| Task | Script |
| --- | --- |
| Scalp EEG | [training/sensor/train.py](training/sensor/train.py) |
| MI-DGHCL on scalp EEG | [training/sensor/train_mi_dghcl.py](training/sensor/train_mi_dghcl.py) |
| Cortical parcels or selected RoIs | [training/source/train.py](training/source/train.py) |
| Verify EEG results | [training/sensor/verify.py](training/sensor/verify.py) |
| Verify source results | [training/source/verify.py](training/source/verify.py) |

## Acknowledgements

We thank the dataset providers and the developers of [MNE-Python](https://github.com/mne-tools/mne-python), [DPEEG](https://dpeeg.readthedocs.io/), [MSVTNet](https://github.com/SheepTAO/MSVTNet), and [Mamba](https://github.com/state-spaces/mamba).
