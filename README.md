# EDSR-X4: Single-Image Super-Resolution

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15.0%2Bcu132-ee4c2c)
![Dataset](https://img.shields.io/badge/Dataset-DIV2K-green)
![Scale](https://img.shields.io/badge/Super--Resolution-%C3%974-purple)
![Status](https://img.shields.io/badge/Implementation-Completed-success)

A PyTorch implementation of an Enhanced Deep Residual Network (EDSR) for ×4 Single-Image Super-Resolution (SISR). The model is trained from scratch using the DIV2K dataset and evaluated against Bicubic interpolation on the 100-image DIV2K validation set.

Developed as part of the Deep Learning course at Vrije Universiteit Brussel (VUB), academic year 2026–2027.

---

## 1. Project Overview

Single-Image Super-Resolution (SISR) aims to reconstruct a high-resolution (HR) image from a low-resolution (LR) input.

This project implements an EDSR-baseline-style architecture that learns to reconstruct RGB images at four times the original spatial resolution.

The main objectives are:

- Implement the EDSR architecture using PyTorch.
- Develop an aligned LR-HR image preprocessing pipeline.
- Train the network using the DIV2K dataset.
- Implement ×4 image reconstruction.
- Evaluate reconstruction quality using PSNR, SSIM and LPIPS.
- Compare EDSR against Bicubic interpolation.
- Conduct quantitative and qualitative performance analysis.
- Ensure reproducibility through documented configurations, checkpoints and evaluation procedures.

**Project status:** Model implementation, training and experimental evaluation are completed. The academic report and presentation are separate deliverables.

## 2. Model Architecture

The project implements the baseline configuration of Enhanced Deep Residual Networks (EDSR), based on Lim et al. (2017).

The architecture consists of:

- Shallow feature extraction using a convolutional layer.
- 16 residual blocks.
- 64 feature channels.
- Two convolutional layers within each residual block.
- Local residual connections.
- Global residual connection.
- Two successive ×2 PixelShuffle upsampling stages.
- Final RGB reconstruction layer.

Batch normalization is omitted, following the EDSR design.

### Architecture Configuration

| Parameter | Value |
|---|---|
| Architecture | EDSR-baseline |
| Upscaling factor | ×4 |
| Input channels | 3 |
| Output channels | 3 |
| Residual blocks | 16 |
| Feature channels | 64 |
| Kernel size | 3 × 3 |
| Batch normalization | None |
| Upsampling | PixelShuffle |
| Trainable parameters | 1,517,571 |

The implemented architecture produces an output with four times the height and width of the input image.

For further details, see [`docs/architecture.md`](docs/architecture.md).

## 3. Dataset

The project uses the [DIV2K dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/), which contains high-resolution images and corresponding bicubic-downsampled low-resolution images.

The following dataset splits are used:

| Split | Number of images |
|---|---:|
| Training | 800 |
| Validation | 100 |

### Required Dataset Archives

- `DIV2K_train_HR.zip`
- `DIV2K_train_LR_bicubic_X4.zip`
- `DIV2K_valid_HR.zip`
- `DIV2K_valid_LR_bicubic_X4.zip`

The dataset is not included in this repository.

### Data Preprocessing

| Parameter | Value |
|---|---|
| Upscaling factor | ×4 |
| LR patch size | 40 × 40 |
| HR patch size | 160 × 160 |
| Patches per training image | 20 |
| Total training patches | 16,000 |
| Image format | RGB |
| Pixel range | [0, 1] |

Training patches are extracted dynamically from corresponding LR-HR image coordinates.

Paired augmentation includes random horizontal flips and rotations by multiples of 90 degrees. The same transformations are applied to both LR and HR images.

Validation is performed using complete images without random cropping or augmentation.

For dataset installation and verification instructions, see [`data/README.md`](data/README.md).

## 4. Training Configuration

The EDSR model was trained from scratch using the following configuration.

| Parameter | Value |
|---|---|
| Epochs | 100 |
| Batch size | 16 |
| Loss function | L1 Loss |
| Optimizer | Adam |
| Initial learning rate | 0.0001 |
| Adam beta values | (0.9, 0.999) |
| Adam epsilon | 1e-8 |
| Learning-rate scheduler | StepLR |
| Scheduler step size | 50 epochs |
| Scheduler gamma | 0.5 |
| Random seed | 42 |

### Training Performance

The training process completed 100 epochs.

The best checkpoint was obtained at epoch 96.

| Metric | Initial | Best / Final |
|---|---:|---:|
| Training L1 loss | 0.039110 | 0.024600 |
| Validation PSNR | 26.9626 dB | 28.7892 dB |
| Validation SSIM | 0.7613 | 0.8136 |

The training L1 loss decreased by approximately 37.10%.

The best model was selected using mean validation RGB PSNR.

Two checkpoints are provided:

- `checkpoints/best_model.pth` — inference-ready weights from the best epoch.
- `checkpoints/latest_checkpoint.pth` — complete resumable training state from epoch 100, including optimizer, scheduler, history and best-model weights.

The checkpoint consistency verification confirms that the standalone best weights and the best weights embedded in the latest checkpoint are identical.

### Training Hardware and Environment

The completed experiment was conducted locally using VS Code and a Python virtual environment.

| Component | Configuration |
|---|---|
| Operating system | Windows 11 |
| Python | 3.11.9 |
| PyTorch | 2.15.0+cu132 |
| Torchvision | 0.29.2+cu132 |
| CUDA runtime | 13.2 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| GPU memory | 8 GB |

## 5. Experimental Results

The trained EDSR model was evaluated against Bicubic interpolation using all 100 DIV2K validation images.

### 5.1 RGB Evaluation

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Bicubic | 26.8081 | 0.7552 | 0.4115 |
| **EDSR (Ours)** | **28.7893** | **0.8136** | **0.2807** |

EDSR achieved the following mean per-image improvements over Bicubic:

- **PSNR:** +1.9811 dB.
- **SSIM:** +0.0584.
- **LPIPS:** 0.1308 lower.

EDSR outperformed Bicubic on all 100 validation images for each of the three metrics.

### 5.2 Y-Channel Evaluation

PSNR and SSIM were additionally calculated using limited-range BT.601 luminance.

| Method | Y-Channel PSNR (dB) ↑ | Y-Channel SSIM ↑ |
|---|---:|---:|
| Bicubic | 28.2276 | 0.7775 |
| **EDSR (Ours)** | **30.2489** | **0.8330** |

Mean per-image improvements:

- **Y-channel PSNR:** +2.0212 dB.
- **Y-channel SSIM:** +0.0555.

EDSR outperformed Bicubic on all 100 validation images for both Y-channel metrics.

**Important LPIPS clarification:** LPIPS is calculated using RGB images, including during Y-channel evaluation. Therefore, the LPIPS value in the Y-channel evaluation CSV is still an RGB perceptual metric, not a Y-only metric.

### 5.3 Evaluation Methodology

The following evaluation protocol is applied consistently to Bicubic and EDSR:

- Full-image ×4 inference.
- Evaluation on the same 100 DIV2K validation images.
- Predictions clamped to [0, 1].
- Predictions and references quantized to 8-bit values.
- Four HR pixels removed from each image border.
- Per-image PSNR and SSIM calculated and averaged equally.
- LPIPS calculated using the AlexNet v0.1 network.

Bicubic interpolation is implemented using PyTorch's `F.interpolate(mode="bicubic", align_corners=False)`. It does not use MATLAB's `imresize` implementation.

The validation set was also used for checkpoint selection. Therefore, these results should not be interpreted as an independent test-set estimate.

### 5.4 Published Literature Comparisons

Published A+, SRCNN and VDSR results are included as literature references only.

These methods were not reimplemented or locally evaluated in this project. Their published metrics may use different evaluation protocols and should not be interpreted as directly reproduced experimental results.

## 6. Training and Qualitative Visualizations

The repository includes the training curves and qualitative image comparisons generated during experimentation.

### Training Curves

**Training Loss**

![Training Loss](results/figures/training_curves/training_loss.png)

**Validation PSNR**

![Validation PSNR](results/figures/training_curves/validation_psnr.png)

**Validation SSIM**

![Validation SSIM](results/figures/training_curves/validation_ssim.png)

**Learning Rate**

![Learning Rate](results/figures/training_curves/learning_rate.png)


### Qualitative Reconstruction

The following comparisons illustrate the low-resolution
input, Bicubic interpolation, EDSR reconstruction and
high-resolution ground truth.

![Patch 0821](results/figures/patches/0821_x380_y180.png)

![Patch 0896](results/figures/patches/0896_x420_y360.png)

![Patch 0829](results/figures/patches/0829_x1180_y700.png)

![Patch 0866](results/figures/patches/0866_x1060_y1080.png)


## 7. Repository Structure

```text
EDSR-X4-Deep-Learning-Project/
│
├── checkpoints/
│   ├── best_model.pth
│   ├── latest_checkpoint.pth
│   └── training_history.csv
│
├── configs/
│   └── edsr_x4.yaml
│
├── data/
│   └── README.md
│
├── docs/
│   ├── architecture.md
│   ├── evaluation_protocol.md
│   ├── phase_7_5_validation.md
│   └── training_protocol.md
│
├── results/
│   ├── analysis/
│   ├── analysis_y/
│   ├── evaluation/
│   │   ├── bicubic/
│   │   ├── bicubic_y/
│   │   ├── edsr/
│   │   └── edsr_y/
│   ├── figures/
│   ├── literature/
│   └── metrics/
│
├── scripts/
│   ├── analyze_results.py
│   ├── download_dataset.py
│   ├── evaluate.py
│   ├── evaluate_baselines.py
│   ├── generate_figures.py
│   ├── inspect_checkpoints.py
│   ├── make_patches.py
│   ├── train.py
│   ├── verify_checkpoint_consistency.py
│   └── verify_dataset.py
│
├── src/
│   ├── baselines/
│   ├── datasets/
│   ├── evaluation/
│   ├── models/
│   ├── training/
│   └── utils/
│
├── tests/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 8. Installation

### 8.1 Clone the Repository

```bash
git clone https://github.com/OmarSharieff/EDSR-X4-Deep-Learning-Project.git

cd EDSR-X4-Deep-Learning-Project
```

### 8.2 Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 8.3 Install Dependencies

For the tested NVIDIA CUDA environment, install PyTorch and Torchvision separately:

```bash
python -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
```

Install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

For other operating systems or hardware, select the appropriate PyTorch installation from:

https://pytorch.org/get-started/locally/

### 8.4 Verify Installation

```bash
python -m pip check
```

Check GPU availability:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU detected')"
```

## 9. Usage

All commands should be executed from the repository root.

### 9.1 Download the Dataset

```bash
python -m scripts.download_dataset --root-dir data/DIV2K
```

### 9.2 Verify the Dataset

```bash
python -m scripts.verify_dataset --root-dir data/DIV2K
```

### 9.3 Train the Model

To reproduce training from scratch, use a separate output directory to avoid overwriting the submitted checkpoints:

```bash
python -m scripts.train --config configs/edsr_x4.yaml --device cuda --epochs 100 --batch-size 16 --save-dir runs/reproduction
```

### 9.4 Resume Training

To resume an interrupted run, provide its latest checkpoint and the same save directory:

```bash
python -m scripts.train --config configs/edsr_x4.yaml --device cuda --epochs 100 --resume checkpoints/latest_checkpoint.pth
```

The epoch argument represents the total target number of epochs, not the number of additional epochs.

### 9.5 Evaluate Bicubic

```bash
python -m scripts.evaluate_baselines
```

### 9.6 Evaluate EDSR

```bash
python -m scripts.evaluate --checkpoint checkpoints/best_model.pth
```

### 9.7 Perform Y-Channel Evaluation

Bicubic:

```bash
python -m scripts.evaluate_baselines --color y --output-dir results/evaluation/bicubic_y
```

EDSR:

```bash
python -m scripts.evaluate --checkpoint checkpoints/best_model.pth --color y --output-dir results/evaluation/edsr_y
```

### 9.8 Analyze Experimental Results

RGB:

```bash
python -m scripts.analyze_results --bicubic-dir results/evaluation/bicubic --edsr-dir results/evaluation/edsr --output-dir results/analysis
```

Y-channel:

```bash
python -m scripts.analyze_results --bicubic-dir results/evaluation/bicubic_y --edsr-dir results/evaluation/edsr_y --output-dir results/analysis_y
```

### 9.9 Inspect Checkpoints

```bash
python -m scripts.inspect_checkpoints
```

Verify checkpoint consistency:

```bash
python -m scripts.verify_checkpoint_consistency
```

### 9.10 Run Automated Tests

```bash
python -m pytest tests/ -v
```

## 10. Team Contributions

The project was developed collaboratively by three members, with work divided across the following major areas:

| Workstream | Main responsibilities |
|---|---|
| Data Engineering and Training Pipeline | Dataset preparation, preprocessing, augmentation, DataLoader implementation and training infrastructure |
| Model Architecture and Optimization | EDSR implementation, residual blocks, upsampling, model configuration and training optimization |
| Baselines and Experimental Evaluation | Bicubic baseline, metric implementation, evaluation, result analysis and visualization |

Integration, testing, experimental review and final documentation were collaborative activities.

## 11. References

1. Lim, B., Son, S., Kim, H., Nah, S., and Lee, K. M. (2017). Enhanced Deep Residual Networks for Single Image Super-Resolution. *CVPR Workshops*.

2. Timofte, R., De Smet, V., and Van Gool, L. (2014). A+: Adjusted Anchored Neighborhood Regression for Fast Super-Resolution. *ACCV*.

3. Kim, J., Lee, J. K., and Lee, K. M. (2016). Accurate Image Super-Resolution Using Very Deep Convolutional Networks. *CVPR*.

4. Shi, W., et al. (2016). Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network. *CVPR*.

5. Zhang, R., et al. (2018). The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. *CVPR*.

## 12. Academic Information

- **University:** Vrije Universiteit Brussel (VUB)
- **Course:** Deep Learning
- **Academic Year:** 2026–2027
- **Project:** EDSR-based ×4 Single-Image Super-Resolution
- **Team:** Mohammad Omar Sharieff, Syed Fahad Ali & Kawtar Bidoukhach
