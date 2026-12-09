# ResNet-18 vs. ViT on CIFAR-10

**English** | [简体中文](README.zh-CN.md)

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-CIFAR--10-4c72b0)

A controlled comparison of a CNN (ResNet-18) and a Vision Transformer (ViT-Small) on CIFAR-10.
Both models are trained **from scratch** under the same schedule, data split and evaluation protocol,
so the only variable is the architecture.

Coursework for **JC3509 Machine Learning** (individual assessment).

## Key takeaway

> ResNet-18 reaches **91.24%** test accuracy with half the parameters and about one third of the
> training time. ViT-Small trained from scratch on 45k images only reaches **72.47%** — consistent
> with the known result that ViTs rely on large-scale pre-training and underperform CNNs when
> trained on small datasets from scratch.

## Results

| Metric | ResNet-18 | ViT-Small |
|---|---:|---:|
| Test accuracy | **91.24%** | 72.47% |
| Macro F1 | **0.9123** | 0.7235 |
| Parameters | 11,181,642 | 21,669,514 |
| Training time (RTX 4050) | 2,548.6 s (~42 min) | 7,276.2 s (~121 min) |

![Performance comparison](results/comparison_bar.png)

<p align="center">
  <img src="results/training_curves.png" width="100%" alt="Training curves">
</p>

| ResNet-18 | ViT-Small |
|:---:|:---:|
| ![ResNet-18 confusion matrix](results/resnet_confusion.png) | ![ViT confusion matrix](results/vit_confusion.png) |

The full write-up is in [`docs/report.pdf`](docs/report.pdf).

## Repository structure

```
JC3509_Assessment_46/
├── README.md                # this file
├── README.zh-CN.md          # Chinese version
├── requirements.txt
├── src/
│   ├── data_loader.py       # CIFAR-10 loading, transforms, train/val/test split
│   ├── train_resnet.py      # train ResNet-18 from scratch
│   ├── train_vit.py         # train ViT-Small (timm) from scratch
│   └── evaluate.py          # test metrics, confusion matrices, comparison plots
├── docs/
│   ├── report.pdf           # project report
│   └── assignment-brief.pdf # original coursework brief
├── results/                 # metrics (JSON) and figures (PNG) produced by the runs
├── models/                  # trained weights (not tracked — regenerate locally)
└── data/                    # CIFAR-10 (auto-downloaded, not tracked)
```

## Setup

Python 3.10 and an NVIDIA GPU were used (RTX 4050, 6 GB VRAM, CUDA 12.1). CPU will work but
training is much slower.

```bash
pip install -r requirements.txt
# install the CUDA build of PyTorch matching your driver, e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available())"
```

The dataset is downloaded automatically by `torchvision.datasets.CIFAR10` into `./data/` on first
run. For an offline setup, download
[`cifar-10-python.tar.gz`](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz), extract it,
and place the `cifar-10-batches-py/` folder under `data/`.

## Usage

Run **from the repository root** — the scripts use paths relative to the working directory
(`./data`, `./models`, `./results`).

```bash
python src/data_loader.py      # sanity check: prints dataset sizes and one batch shape
python src/train_resnet.py     # ~40 min on an RTX 4050
python src/train_vit.py        # ~2 h on an RTX 4050
python src/evaluate.py         # test metrics + all figures in results/
```

The trained weights (`models/resnet18_best.pth`, `models/vit_best.pth`) are not committed.
Run the two training scripts first, then `evaluate.py` will reproduce every figure in `results/`.

## Training configuration

| | ResNet-18 | ViT-Small |
|---|---|---|
| Input resolution | 224 × 224 | 224 × 224 |
| Epochs | 20 | 20 |
| Batch size | 64 | 64 |
| Optimizer | Adam (lr 1e-3) | AdamW (lr 1e-4) |
| LR schedule | Cosine annealing | Cosine annealing |
| Weight decay | 1e-4 | 1e-4 |
| Pretrained weights | none | none |

Train/val/test split is 45,000 / 5,000 / 10,000. Random seed 42 is fixed everywhere
(`random`, `numpy`, `torch`, and the `random_split` generator), and cuDNN runs in deterministic
mode, so re-running produces the same numbers on the same hardware.

## Notes

- **ViT needs scale.** Training a ViT from scratch on CIFAR-10-size data leaves it far below a CNN
  of comparable compute; pretraining on a large dataset is what closes the gap.
- **GPU download timeouts.** Installing the CUDA PyTorch wheel can time out behind a proxy/VPN —
  disabling the VPN during installation usually fixes it.
- **`ModuleNotFoundError: data_loader`.** Run the scripts as `python src/<script>.py` from the
  repository root rather than from another directory.
