# SAM-MPC

Interactive computer vision toolkit for dataset generation, probabilistic color modeling, and real-time image segmentation.

## Overview

SAM-MPC combines Meta's Segment Anything Model (SAM) with probabilistic color modeling to support an end-to-end workflow for image segmentation: assisted annotation, dataset curation, model training, real-time inference, and distribution visualization.

The project was developed in an academic machine learning setting and highlights practical work in segmentation pipelines, probabilistic modeling, modular software design, and reproducible experimentation.

## Problem

Building segmentation systems often requires both high-quality masks and lightweight models that can be trained and deployed efficiently. This project addresses that by combining:

- assisted annotation with `SAM`
- automatic mask curation
- probabilistic segmentation using `GMM` and histogram-based models
- real-time inference with optional Bayesian refinement
- visualization tools for inspecting learned distributions

## Core Capabilities

- Assisted segmentation dataset creation
- Three-value mask generation (`background`, `object`, `ignore border`)
- Probabilistic model training with `GMM` and histogram approaches
- Optional feature projection and high-dimensional training
- Real-time inference over camera input
- Scientific visualization of learned distributions
- Automated generation of result figures and tables

## Technical Highlights

- `SAM`-based annotation workflow
- Probabilistic segmentation with `Gaussian Mixture Models`
- Bayesian refinement for smoother masks
- Modular architecture with separated services
- Scientific inspection of learned color distributions
- Automated testing and benchmarking

## Tech Stack

- `Python`
- `OpenCV`
- `NumPy`
- `matplotlib`
- `pytest`
- `pytest-benchmark`
- `uv`
- `SAM (Meta Segment Anything)`

## Quick Start

### Setup

```bash
chmod +x setup_env_uv.sh
./setup_env_uv.sh
./download_sam.sh
```

### Run annotation

```bash
uv run capture_app.py --model models/sam_vit_b_01ec64.pth
```

### Train a GMM model

```bash
uv run train_app.py --type gmm --k 4 --lambda 0.01
```

### Run real-time inference

```bash
uv run infer_app.py --model models/model.npz --iterations 5 --sigma 1.0
```

### Inspect learned distributions

```bash
uv run view_app.py --model models/model.npz --all-pairs
```

## Architecture

Main entry points:

- `capture_app.py`
- `train_app.py`
- `infer_app.py`
- `view_app.py`

Main modules:

- `modules/capture/`
- `modules/train/`
- `modules/infer/`
- `modules/view/`
- `shared/`
- `tests/`

## Validation

- automated test suite with `94` tests
- benchmark support with `pytest-benchmark`
- real-time segmentation workflow validated through interactive applications

## Why This Project Matters

This repository shows experience in:

- applied computer vision
- interactive data tooling
- probabilistic machine learning
- segmentation pipelines
- modular Python system design

## Academic Context

Originally developed as a university machine learning project and preserved here as a portfolio artifact.
