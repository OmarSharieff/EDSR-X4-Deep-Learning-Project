
# EDSR-X4 — Deep Learning Project

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![Dataset](https://img.shields.io/badge/Dataset-DIV2K-green)
![Scale](https://img.shields.io/badge/Upscaling-X4-purple)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

## Overview

This project implements Single-Image Super-Resolution (SISR)
using Enhanced Deep Residual Networks (EDSR) to reconstruct
high-resolution images from low-resolution inputs with an
upscaling factor of ×4.

The model will be implemented using PyTorch, trained on the
DIV2K dataset, and evaluated against classical and deep
learning-based super-resolution methods.

This project is developed as part of the Deep Learning
course at Vrije Universiteit Brussel (VUB) for the academic
year 2026–2027.

## Objectives

- Implement the EDSR architecture using PyTorch.
- Develop an aligned LR-HR image preprocessing pipeline.
- Train the model on the DIV2K training dataset.
- Reconstruct images with an upscaling factor of ×4.
- Evaluate the model using PSNR, SSIM, and LPIPS.
- Compare performance against Bicubic, A+, and VDSR.
- Conduct quantitative and qualitative performance analysis.
- Ensure reproducibility of the implementation and experiments.

## Architecture

The proposed EDSR architecture consists of:

- Shallow feature extraction.
- 16 residual blocks.
- 64 feature channels.
- Local and global residual connections.
- Progressive Pixel Shuffle upsampling.
- Final RGB image reconstruction.

### Model Configuration

| Parameter | Proposed Value |
|---|---|
| Architecture | EDSR |
| Upscaling Factor | ×4 |
| Residual Blocks | 16 |
| Feature Channels | 64 |
| LR Patch Size | 40 × 40 |
| HR Patch Size | 160 × 160 |
| Patches per Image | 20 |
| Loss Function | L1 Loss |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Batch Size | 16 |
| Initial Epoch Target | 100 |

The configuration may be updated based on experimental
results and available computational resources.

## Dataset

The DIVerse 2K (DIV2K) dataset will be used for training
and evaluation.

Official dataset:
https://data.vision.ee.ethz.ch/cvl/DIV2K/

| Dataset | Number of Image Pairs |
|---|---:|
| Training | 800 |
| Validation | 100 |

The following dataset folders are required:

- DIV2K_train_HR
- DIV2K_train_LR_bicubic/X4
- DIV2K_valid_HR
- DIV2K_valid_LR_bicubic/X4

Training will be performed using aligned image patches.
Evaluation will be performed on full validation images.

The dataset is not included in this repository.

## Repository Structure

    EDSR-X4-Deep-Learning-Project/
    ├── configs/          # Experiment configurations
    ├── data/             # Dataset location and instructions
    ├── src/
    │   ├── datasets/     # Data loading and preprocessing
    │   ├── models/       # EDSR architecture
    │   ├── training/     # Training and checkpointing
    │   ├── baselines/    # Baseline methods
    │   ├── evaluation/   # Metrics and visualization
    │   └── utils/        # Shared utilities
    ├── scripts/          # Executable project scripts
    ├── notebooks/        # Exploration and Colab notebooks
    ├── tests/            # Automated tests
    ├── checkpoints/      # Saved model weights
    ├── logs/             # Training logs
    ├── results/          # Experimental results
    ├── docs/             # Technical documentation
    ├── references/       # Project reference materials
    ├── report/           # Final academic report
    ├── presentation/     # Presentation materials
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| PyTorch | Deep learning implementation |
| Torchvision | Image processing utilities |
| NumPy | Numerical operations |
| Pillow | Image loading and saving |
| OpenCV | Image processing and interpolation |
| Scikit-image | PSNR and SSIM evaluation |
| LPIPS | Perceptual similarity evaluation |
| Matplotlib | Data and results visualization |
| Pandas | Experimental results management |
| TensorBoard | Training monitoring |
| Pytest | Automated testing |
| Google Colab | GPU-based model training |
| Google Drive | Dataset and checkpoint storage |
| GitHub | Version control and collaboration |

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/OmarSharieff/EDSR-X4-Deep-Learning-Project
cd EDSR-X4-Deep-Learning-Project
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

Install the appropriate PyTorch version for your hardware
using the official PyTorch installation instructions:

https://pytorch.org/get-started/locally/

Then install the remaining project dependencies:

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download the required DIV2K dataset folders and place
them inside the following directory:

    data/DIV2K/

Ensure that the X4 bicubic low-resolution images are used.

## Usage

The following command interfaces are planned and will be
updated once the corresponding scripts are implemented.

### Verify Dataset

```bash
python -m scripts.verify_dataset
```

### Train the Model

```bash
python -m scripts.train --config configs/edsr_x4.yaml
```

### Resume Training

```bash
python -m scripts.train --config configs/edsr_x4.yaml --resume checkpoints/latest_checkpoint.pth
```

### Evaluate the Model

```bash
python -m scripts.evaluate --checkpoint checkpoints/best_model.pth
```

### Evaluate Baselines

```bash
python -m scripts.evaluate_baselines
```

### Generate Result Figures

```bash
python -m scripts.generate_figures
```

### Run Tests

```bash
python -m pytest tests/ -v
```

## Evaluation Metrics

| Metric | Description | Desired Direction |
|---|---|---|
| PSNR | Pixel-level reconstruction accuracy | Higher |
| SSIM | Structural similarity | Higher |
| LPIPS | Perceptual similarity | Lower |

## Baseline Methods

The proposed EDSR implementation will be compared against:

1. Bicubic Interpolation
2. Adjusted Anchored Neighborhood Regression (A+)
3. Very Deep Super-Resolution (VDSR)

## Experimental Results

Results will be updated following model training
and evaluation.

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| Bicubic | TBD | TBD | TBD |
| A+ | TBD | TBD | TBD |
| VDSR | TBD | TBD | TBD |
| EDSR (Ours) | TBD | TBD | TBD |

## Team Members and Contributions

The project is developed collaboratively by three members.

| Member | Assigned Responsibilities |
|---|---|
| Member 1 | Dataset Engineering and Training Infrastructure |
| Member 2 | EDSR Architecture and Model Optimization |
| Member 3 | Baselines, Evaluation and Experimental Analysis |

### Member 1

- Dataset loading and verification.
- Image preprocessing and patch extraction.
- Data augmentation.
- Training pipeline implementation.
- Checkpoint management.
- Dataset and training tests.

### Member 2

- EDSR architecture implementation.
- Residual blocks and Pixel Shuffle.
- Loss and optimizer configuration.
- Hyperparameter optimization.
- Model verification and testing.
- Architecture experiments.

### Member 3

- Baseline implementation and integration.
- PSNR, SSIM, and LPIPS evaluation.
- Full-image inference.
- Quantitative and qualitative analysis.
- Results visualization.
- Evaluation testing.

All members will contribute to integration, code reviews,
model training, documentation, and presentation preparation.

Actual completed contributions will be documented throughout
the development process.

## Collaboration Workflow

- Each member works on their assigned feature branch.
- Direct commits to main should be avoided.
- Feature branches should be synchronized regularly.
- Changes should be submitted through pull requests.
- Pull requests should be reviewed before merging.
- Datasets and model checkpoints are stored externally.
- All members must understand the complete codebase.

## Project Status

- [ ] Project initialization
- [ ] Literature review
- [ ] Dataset engineering
- [ ] EDSR architecture implementation
- [ ] Baseline implementation and research
- [ ] Evaluation framework
- [ ] Pipeline integration
- [ ] Model training
- [ ] Experimental evaluation
- [ ] Final report
- [ ] Presentation preparation

## References

1. Lim et al. Enhanced Deep Residual Networks for Single
   Image Super-Resolution. CVPR Workshops, 2017.

2. Timofte et al. A+: Adjusted Anchored Neighborhood
   Regression for Fast Super-Resolution. ACCV, 2014.

3. Kim et al. Accurate Image Super-Resolution Using
   Very Deep Convolutional Networks. CVPR, 2016.

4. Shi et al. Real-Time Single Image and Video
   Super-Resolution Using an Efficient Sub-Pixel
   Convolutional Neural Network. CVPR, 2016.

5. Zhang et al. The Unreasonable Effectiveness of Deep
   Features as a Perceptual Metric. CVPR, 2018.

## Academic Information

- University: Vrije Universiteit Brussel (VUB)
- Course: Deep Learning
- Academic Year: 2026–2027
- Project: Image Super-Resolution
- Submission Deadline: 6 January 2027, 23:59
