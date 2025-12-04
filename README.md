# DeepLearning HW5 – Diffusion Models on CIFAR-10

This repository contains the code and results for Homework 5, where we train and evaluate Denoising Diffusion Probabilistic Models (DDPMs) on the CIFAR-10 dataset and compare a baseline implementation to an advanced variant.

## Files

- **DDPM.ipynb**  
  Jupyter notebook for the **baseline DDPM (version 1)**:
  - Uses a standard U-Net denoiser with a linear noise schedule and 1000 diffusion steps.
  - Trains the model from scratch on CIFAR-10.
  - Logs training loss and periodically computes FID using an InceptionV3 feature extractor.
  - Generates sample images from the trained model.

- **DDPM_V2.ipynb**  
  Jupyter notebook for the **advanced DDPM variant (version 2)**:
  - Uses a larger, attention-augmented U-Net.
  - Trains with mixed precision and an Exponential Moving Average (EMA) of the weights.
  - Evaluates sample quality with FID and compares against the baseline model.
  - Produces additional sample images and curves for analysis.

- **DDPM_LOSS.npy**  
  Numpy array storing the per-epoch training loss values for the DDPM experiment (used to plot loss curves).

- **DDPM_LOSS.pdf**  
  Plot of the DDPM training loss versus epoch, generated from `DDPM_LOSS.npy`.

- **DDPM_FID.npy**  
  Numpy array storing the FID values recorded during training (for the DDPM experiment where FID evaluation was enabled).

- **DDPM_FID.pdf**  
  Plot of FID versus training epoch, generated from `DDPM_FID.npy`.

- **README.md**  
  This file, describing the contents of the repository.

## Overview

Both notebooks implement DDPM-style generative models on CIFAR-10, trained from scratch. The baseline model follows a standard U-Net configuration, while the advanced model increases capacity and stability through architectural changes (attention, wider channels) and improved training techniques (mixed precision, EMA). The `.npy` and `.pdf` files contain the logged metrics and corresponding plots used in the report to compare the two versions in terms of convergence and sample quality.
