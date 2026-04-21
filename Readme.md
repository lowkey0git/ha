# CelebA Face GAN

A Deep Convolutional Generative Adversarial Network (DCGAN) trained on the CelebA-HQ dataset to generate realistic human face images at 64×64 resolution.

---

## Overview

This project implements the DCGAN architecture from scratch in PyTorch, trained on celebrity face images sourced from Hugging Face's `eurecom-ds/celeba_hq_mask` dataset. A Generator learns to synthesize photorealistic faces from random noise, while a Discriminator learns to distinguish real images from generated ones — the two networks competing in an adversarial game until the Generator produces convincing outputs.

---

## Architecture

### Generator
Takes a 100-dimensional latent noise vector and upsamples through 5 transposed convolution layers to a 3×64×64 RGB image.

```
Input:  z ~ N(0, 1) → shape (batch, 100, 1, 1)
ConvTranspose2d(100 → 512) → BN → ReLU   [4×4]
ConvTranspose2d(512 → 256) → BN → ReLU   [8×8]
ConvTranspose2d(256 → 128) → BN → ReLU   [16×16]
ConvTranspose2d(128 →  64) → BN → ReLU   [32×32]
ConvTranspose2d( 64 →   3) → Tanh        [64×64]
Output: image ∈ [-1, 1]³
```

### Discriminator
A mirror of the Generator — 5 strided convolution layers that compress a 3×64×64 image down to a single real/fake probability.

```
Input:  image shape (batch, 3, 64, 64)
Conv2d( 3 →  64) → LeakyReLU(0.2)
Conv2d(64 → 128) → BN → LeakyReLU(0.2)
Conv2d(128 → 256) → BN → LeakyReLU(0.2)
Conv2d(256 → 512) → BN → LeakyReLU(0.2)
Conv2d(512 →   1) → Sigmoid
Output: scalar ∈ (0, 1)
```

---

## Hyperparameters

| Parameter | Value |
|---|---|
| Image size | 64×64 |
| Latent vector size (`nz`) | 100 |
| Generator filters (`ngf`) | 64 |
| Discriminator filters (`ndf`) | 64 |
| Batch size | 128 |
| Epochs | 5 |
| Learning rate | 0.0002 |
| Adam β₁ | 0.5 |
| Adam β₂ | 0.999 |
| Loss function | BCELoss |

---

## Requirements

```
torch
torchvision
datasets          # Hugging Face
matplotlib
numpy
```

Install with:

```bash
pip install torch torchvision datasets matplotlib numpy
```

---

## Usage

### Train

```bash
python train.py
```

Training prints loss every 50 batches and saves generated image snapshots every 500 iterations. Checkpoints are saved to disk after training completes.

### Output Files

| File | Description |
|---|---|
| `generator.pth` | Saved Generator weights |
| `discriminator.pth` | Saved Discriminator weights |

### Load & Generate (Inference)

```python
import torch
from model import Generator   # or paste the class directly

nz = 100
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

netG = Generator().to(device)
netG.load_state_dict(torch.load("generator.pth", map_location=device))
netG.eval()

noise = torch.randn(64, nz, 1, 1, device=device)
with torch.no_grad():
    fake_images = netG(noise)   # shape: (64, 3, 64, 64), values in [-1, 1]
```

---

## Training Details

**Weight initialization** follows the DCGAN paper — Conv layers are initialized from `N(0, 0.02)`, BatchNorm weights from `N(1, 0.02)`, BatchNorm biases to 0.

**Discriminator training step:**
1. Forward pass real images → compute `errD_real` against label `1`
2. Forward pass fake images (detached) → compute `errD_fake` against label `0`
3. Total `errD = errD_real + errD_fake`, backprop, step

**Generator training step:**
1. Forward pass fake images through updated Discriminator
2. Compute `errG` against label `1` (Generator wants Discriminator to believe fakes are real)
3. Backprop through Generator only, step

---

## Results

After 5 epochs the training curve should show `Loss_D` stabilizing around 0.5–1.0 and `Loss_G` between 1.5–3.0, indicating a healthy adversarial balance. The animation produced at the end of training visualizes the Generator's progress across checkpoints.

---

## Dataset

**CelebA-HQ Mask** — loaded via Hugging Face Datasets:

```python
load_dataset("eurecom-ds/celeba_hq_mask", split="train")
```

Images are resized to 64×64, center-cropped, and normalized to `[-1, 1]` per channel to match the Generator's `Tanh` output range.

---

## References

- Radford, A., Metz, L., & Chintala, S. (2015). *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks.* [arXiv:1511.06434](https://arxiv.org/abs/1511.06434)
- Goodfellow, I. et al. (2014). *Generative Adversarial Nets.* NeurIPS.
- PyTorch DCGAN Tutorial: https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html
