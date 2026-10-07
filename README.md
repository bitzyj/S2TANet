# 🛰️ S²TANet: SAM2-based Spatiotemporal-Aware Network for Remote Sensing Change Detection

## Abstract

In recent years, deep learning-based methods for remote
sensing change detection have developed rapidly. However, radio-metric
differences between bitemporal images caused by seasonal
or illumination variations often make changed regions difffcult
to detect accurately. Motivated by its multiscale segmentation-oriented
feature representations, we introduce the frozen Segment
Anything Model 2 (SAM2) image encoder into the framework. Based
on this encoder, we propose a SAM2-based spatiotemporal-aware
change detection network (S
2TANet). S
2TANet integrates two com-ponents:
a spatiotemporal-aware (STA) adapter and a dynamic
adaptive scanning change (DASC) decoder. The STA adapter extracts difference features from bitemporal images and
enhances them through spatial attention. In a single forward pass, the attention-guided difference features are fed
back into the bitemporal branches. This operation enhances feature consistency in unchanged regions while enlarging
feature discrepancies in changed regions, thereby mitigating radiometric interference. The DASC decoder is composed
of multiple DASC blocks. Each block employs a dynamic adaptive scanning mechanism. Speciffcally, an offset prediction
network (OPN) predicts offsets for scanning reference points from local features. The predicted offsets displace the
scanning reference points to locate patches of interest and adapt the scanning strategy. This content-dependent scanning
enhances the detection of irregular changes under complex backgrounds. Extensive experiments on SYSU-CD, SECOND-CD,
and LEVIR-CD show that S
2TANet outperforms the strongest competing methods. The corresponding F1-score gains
are 1.87, 2.00, and 0.43 percentage points, respectively.

## Overview

### Pipeline

<p align="center">
  <img src="figures/architecture.png" alt="S2TANet pipeline" width="100%">
</p>

## Getting Started

Run the following commands from the repository root.

### Environment Setup

```bash
conda create -n s2tanet python=3.12 -y
conda activate s2tanet
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

This is a CUDA 12.1 example; other platforms should use the appropriate [PyTorch build](https://pytorch.org/get-started/previous-versions/). The PyTorch backend needs no extension compilation. Optional native build on Linux with a CUDA toolchain: `python -m changedetection.scripts.build_kernels`.

### Pretraining Weights

Download [SAM2 Hiera-Large](https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt) and place it at `checkpoints/sam2_hiera_large.pt`.

### Dataset Preparation

We evaluate S²TANet on three remote sensing change detection datasets: [SYSU-CD](https://github.com/liumency/SYSU-CD), [SECOND-CD](https://pan.baidu.com/s/1CcN9q2JYxWTbRHhZr60QFA?pwd=4bht), and [LEVIR-CD](https://justchenhao.github.io/LEVIR/).

Organize each prepared dataset as follows:

```text
data/SYSU/
├── A/
├── B/
├── label/
└── list/        # train.txt, val.txt, test.txt
```

A, B, and label files must share filenames and dimensions; each split list contains one relative filename per line. Labels must be binary (0/255 or 0/1), including SECOND. Use `data/SECOND` and `data/LEVIR` for the other datasets.

### Evaluation

Use a trained change detection checkpoint:

```bash
python -m changedetection.test --config changedetection/configs/sysu.yaml --weights results/SYSU/best_model.pth
```

### Training

```bash
python -m changedetection.train --config changedetection/configs/sysu.yaml
```

Replace `sysu.yaml` with `second.yaml` or `levir.yaml` for other datasets. Override paths or batch size with `--data-root /path/to/data --batch-size 1`.

## Citation

If you find this work useful, please cite:

```bibtex
@ARTICLE{11715946,
  author={Zhang, Yujie and Wang, Jue and Liu, Wenchao and Wang, Guoqing and Wei, Tianyu and Chen, Liang},
  journal={IEEE Sensors Journal},
  title={S2TANet: SAM2-based Spatiotemporal-Aware Network for Remote Sensing Change Detection},
  year={2026},
  volume={},
  number={},
  pages={1-1},
  keywords={Signal detection;Modeling;Remote sensing;Decoding;Visualization;Land surface;Interference;Buildings;Learning (artificial intelligence);Training;Change detection (CD);deep learning;Segment Anything Model 2 (SAM2);adapter;remote sensing},
  doi={10.1109/JSEN.2026.3736968}
}
```

## Acknowledgment

We thank the authors of [SAM2](https://github.com/facebookresearch/sam2), [DAMamba](https://github.com/ltzovo/DAMamba), [VMamba](https://github.com/MzeroMiko/VMamba), and [Mamba](https://github.com/state-spaces/mamba).
