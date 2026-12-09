# ResNet-18 与 ViT 在 CIFAR-10 上的对比

[English](README.md) | **简体中文**

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-CIFAR--10-4c72b0)

在 CIFAR-10 上对比卷积网络（ResNet-18）与视觉 Transformer（ViT-Small）。两个模型都在**相同
训练计划、相同数据划分、相同评测流程**下**从零开始训练**，唯一变量是网络结构本身。

本项目为 **JC3509 Machine Learning** 课程个人作业。

## 核心结论

> ResNet-18 以约一半的参数量和约三分之一训练时间达到 **91.24%** 的测试准确率；
> ViT-Small 在 4.5 万张训练图上从零训练仅 **72.47%**。这与已有研究的结论一致：
> ViT 依赖大规模预训练，在小数据集上从零训练时明显弱于 CNN。

## 实验结果

| 指标 | ResNet-18 | ViT-Small |
|---|---:|---:|
| 测试准确率 | **91.24%** | 72.47% |
| Macro F1 | **0.9123** | 0.7235 |
| 参数量 | 11,181,642 | 21,669,514 |
| 训练时长（RTX 4050） | 2,548.6 s（约 42 分钟） | 7,276.2 s（约 121 分钟） |

![性能对比](results/comparison_bar.png)

<p align="center">
  <img src="results/training_curves.png" width="100%" alt="训练曲线">
</p>

| ResNet-18 | ViT-Small |
|:---:|:---:|
| ![ResNet-18 混淆矩阵](results/resnet_confusion.png) | ![ViT 混淆矩阵](results/vit_confusion.png) |

完整报告见 [`docs/report.pdf`](docs/report.pdf)。

## 目录结构

```
JC3509_Assessment_46/
├── README.md                # 英文说明
├── README.zh-CN.md          # 本文件
├── requirements.txt
├── src/
│   ├── data_loader.py       # CIFAR-10 加载、预处理、训练/验证/测试划分
│   ├── train_resnet.py      # 从零训练 ResNet-18
│   ├── train_vit.py         # 从零训练 ViT-Small（timm）
│   └── evaluate.py          # 测试集评测、混淆矩阵与对比图
├── docs/
│   ├── report.pdf           # 项目报告
│   └── assignment-brief.pdf # 课程作业原始要求
├── results/                 # 运行产生的指标（JSON）与图表（PNG）
├── models/                  # 模型权重（不入库，需本地重新训练生成）
└── data/                    # CIFAR-10 数据集（自动下载，不入库）
```

## 环境准备

训练使用 Python 3.10 + NVIDIA GPU（RTX 4050，6GB 显存，CUDA 12.1）。CPU 也能运行，但训练会慢很多。

```bash
pip install -r requirements.txt
# 按显卡驱动选择对应 CUDA 版本的 PyTorch，例如：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available())"
```

数据集由 `torchvision.datasets.CIFAR10` 在首次运行时自动下载到 `./data/`。若需离线准备，
可下载 [`cifar-10-python.tar.gz`](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz)，
解压后将 `cifar-10-batches-py/` 放入 `data/`。

## 运行方式

请在**仓库根目录**执行 —— 脚本中的路径（`./data`、`./models`、`./results`）是相对于工作目录的。

```bash
python src/data_loader.py      # 自检：打印数据集规模与一个 batch 的形状
python src/train_resnet.py     # RTX 4050 上约 40 分钟
python src/train_vit.py        # RTX 4050 上约 2 小时
python src/evaluate.py         # 测试指标，并在 results/ 生成全部图表
```

模型权重（`models/resnet18_best.pth`、`models/vit_best.pth`）未提交到仓库。
先运行两个训练脚本，再运行 `evaluate.py`，即可复现 `results/` 下的所有图表。

## 训练配置

| | ResNet-18 | ViT-Small |
|---|---|---|
| 输入分辨率 | 224 × 224 | 224 × 224 |
| Epoch | 20 | 20 |
| Batch size | 64 | 64 |
| 优化器 | Adam（lr 1e-3） | AdamW（lr 1e-4） |
| 学习率策略 | 余弦退火 | 余弦退火 |
| 权重衰减 | 1e-4 | 1e-4 |
| 预训练权重 | 无 | 无 |

训练/验证/测试划分为 45,000 / 5,000 / 10,000。所有随机种子固定为 42
（`random`、`numpy`、`torch` 以及 `random_split` 的生成器），并开启 cuDNN 确定性模式，
在同一硬件上重复运行可得到相同结果。

## 补充说明

- **ViT 对数据规模敏感**：在 CIFAR-10 规模的数据上从零训练 ViT，效果远逊于同量级算力下的 CNN；
  预训练才是缩小差距的关键。
- **GPU 版 PyTorch 下载超时**：在代理/VPN 下安装 CUDA 版本容易超时，安装时暂时关闭 VPN 通常可解决。
- **`ModuleNotFoundError: data_loader`**：请在仓库根目录用 `python src/<脚本>.py` 运行，
  不要切换到其它目录执行。
