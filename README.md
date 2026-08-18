# Mamba Architecture Recreated

A simple PyTorch reimplementation of the Mamba architecture for learning and experimentation.

## Overview

This project is an educational implementation of Mamba, a state space model (SSM) architecture designed for efficient sequence modeling. The goal of this repository is to understand how Mamba works by rebuilding its core components from scratch.

## Project Structure

```text
.
├── train.py       # Training script
├── generate.py    # Text generation / inference script
└── .gitignore
```

## Requirements

* Python 3.10+
* PyTorch

Install dependencies:

```bash
pip install torch
```

## Training

Run the training script:

```bash
python train.py
```

This will train the model using the dataset and configuration defined in the script.

## Generating Text

After training, generate text using:

```bash
python generate.py
```

## Goals

* Recreate the Mamba architecture from scratch
* Understand selective state space models
* Explore efficient alternatives to Transformers
* Build a clean and minimal implementation

## Current Status

This project is currently under development. Features, optimizations, and documentation will be added as the implementation progresses.

## Learning Resources

* Mamba: Linear-Time Sequence Modeling with Selective State Spaces
* State Space Models (SSMs)
* PyTorch Documentation

## Disclaimer

This repository is intended for learning and research purposes. It is not an official implementation of Mamba.
