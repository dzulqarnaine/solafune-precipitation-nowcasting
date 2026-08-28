# Solafune Precipitation Nowcasting

Computer vision project for short-term precipitation nowcasting from multi-sensor geostationary satellite imagery. This repository packages a sanitized version of my Solafune competition solution, adapted from the best submission notebook into reusable Python modules.

![Project cover](assets/cover.webp)

## Overview

The task is to predict a 41x41 precipitation map from recent multi-band satellite frames. The solution uses a U-Net style architecture with sensor-specific alignment, a flow-based temporal alignment block, and multi-seed checkpoint ensembling during inference.

Supported satellite sources in the original competition data:

- Himawari
- GOES
- Meteosat

Target data:

- GPM-IMERG precipitation maps

## Approach

Key modeling choices:

- 16 spectral bands per satellite frame
- 3-frame temporal input window
- Sensor-aware 1x1 alignment layer for Himawari, GOES, and Meteosat
- Flow prior from temporal differences and spatial gradients
- Lightweight FlowWarp module initialized as identity
- U-Net encoder-decoder for 41x41 precipitation regression
- Ensemble inference from multiple independently trained checkpoints
- Non-negative precipitation clipping
- RMSE-focused optimization for leaderboard evaluation

## Repository structure

```text
.
├── README.md
├── assets/
│   └── cover.webp
├── notebooks/
│   └── solafune_precipitation_nowcasting_sanitized.ipynb
├── src/
│   ├── dataset.py
│   ├── inference.py
│   └── model.py
├── requirements.txt
└── .gitignore
```

## What is included

- Public-safe model architecture
- Dataset and test dataset loaders
- Ensemble inference script
- Sanitized notebook without execution outputs
- Example command-line workflow

## What is not included

Competition data, trained weights, submissions, private notes, and raw backup notebooks are not included. The original dataset must be obtained through the competition platform and used according to its rules.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Expected data layout

The inference script expects the competition-style files under a local data directory:

```text
data/
├── evaluation_target.csv
└── ... satellite .tif files ...
```

`evaluation_target.csv` must contain:

- `unique_id`
- `gpm_imerg_filename`

The loader scans the data directory recursively for `.tif` files.

## Inference

Run ensemble inference with one or more checkpoints:

```bash
python -m src.inference \
  --data-root data \
  --evaluation-csv data/evaluation_target.csv \
  --checkpoint checkpoints/model_seed_1.pt \
  --checkpoint checkpoints/model_seed_2.pt \
  --checkpoint checkpoints/model_seed_3.pt \
  --output-dir submission
```

Output:

```text
submission/
├── evaluation_target.csv
└── test_files/
    └── *.tif
```

Create a zip manually if the platform requires it:

```bash
cd submission
zip -r ../submission.zip evaluation_target.csv test_files
```

## Notes

This repository is intended as a reproducible project showcase and code reference. It does not redistribute restricted competition assets.