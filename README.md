# EDSR-X4: Single-Image Super-Resolution

PyTorch implementation of the Enhanced Deep Residual Network (EDSR) single-scale baseline for ×4 single-image super-resolution (SISR). Developed for the Deep Learning course at Vrije Universiteit Brussel (VUB), academic year 2026–2027.

The network was trained from scratch on DIV2K and evaluated on all 100 validation images against locally implemented Bicubic interpolation. Published baseline results are provided separately for context.

## 1. Model and dataset

The model follows the EDSR baseline architecture described by Lim et al. (2017), using residual learning without batch normalization. A shallow convolution extracts features, 16 residual blocks learn features in LR space, a global skip connection preserves shallow features, and two ×2 PixelShuffle stages reconstruct an RGB image at ×4 resolution. Fixed RGB mean subtraction and addition are performed within the model.

| Architecture setting | Value |
|---|---:|
| Input/output channels | 3 / 3 |
| Residual blocks | 16 |
| Feature channels | 64 |
| Kernel size | 3 × 3 |
| Residual scaling | 1.0 |
| Upsampling | Two ×2 PixelShuffle stages |
| Trainable parameters | 1,517,571 |

We use the official [DIV2K dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/) with 800 training pairs and 100 validation pairs. The four required archives are `DIV2K_train_HR.zip`, `DIV2K_train_LR_bicubic_X4.zip`, `DIV2K_valid_HR.zip` and `DIV2K_valid_LR_bicubic_X4.zip`. The dataset is not included in Git.

Expected directory layout after extraction:

```text
data/DIV2K/
├── DIV2K_train_HR/
├── DIV2K_train_LR_bicubic/X4/
├── DIV2K_valid_HR/
└── DIV2K_valid_LR_bicubic/X4/
```

Training uses 20 dynamically sampled, aligned patch pairs per training image (16,000 samples per epoch), with LR patches of 40 × 40 pixels and corresponding HR patches of 160 × 160 pixels. Random horizontal flips and rotations by multiples of 90° are applied identically to both images. Images are converted to RGB float32 tensors in [0, 1]. Small HR dimension remainders are cropped from the bottom and right edges, assuming top-left alignment of the official pairs. Validation uses complete aligned images without random augmentation or patch cropping.

## 2. Training configuration and checkpoints

| Setting | Value |
|---|---|
| Epochs | 100 |
| Batch size | 16 |
| Loss | L1 (mean absolute error) |
| Optimizer | Adam |
| Initial learning rate | 0.0001 |
| Adam betas | (0.9, 0.999) |
| Adam epsilon | 1e-8 |
| Scheduler | StepLR, step size 50, gamma 0.5 |
| Base random seed | 42 |
| DataLoader workers | 0 |
| Self-ensemble | Disabled |

The base seed is set initially, and each epoch uses a seed derived from the base seed and epoch number. Validation during training uses RGB PSNR and SSIM; LPIPS is reserved for final evaluation. The best checkpoint is selected by mean validation RGB PSNR.

Training completed 100 epochs. Training L1 loss decreased from 0.039110 (epoch 1) to 0.024600 (epoch 100), a reduction of approximately 37.10%. The best checkpoint was selected at epoch 96 with validation PSNR 28.7892 dB and SSIM 0.8136. The training history is stored in `checkpoints/training_history.csv`.

- `checkpoints/best_model.pth`: inference-ready model weights from epoch 96.
- `checkpoints/training_history.csv`: training metrics recorded across all 100 epochs.

The complete resumable checkpoint from epoch 100 (including optimizer and scheduler states, history, configuration and run signature) is retained separately by the project team and is not included in the submission. Its embedded best weights were verified to match the submitted `best_model.pth`.

The model was trained locally using Windows 11, Python 3.11.9, PyTorch 2.15.0+cu132, Torchvision 0.29.2+cu132, CUDA runtime 13.2 and an NVIDIA GeForce RTX 4060 Laptop GPU with 8 GB VRAM. These are the recorded experiment environment versions.

## 3. Installation

Clone the repository (skip this if you already have the project files):

```powershell
git clone https://github.com/OmarSharieff/EDSR-X4-Deep-Learning-Project.git
cd EDSR-X4-Deep-Learning-Project
```

Create a Python 3.11 virtual environment on Windows (skip creation if it already exists):

```bash
python -m venv .venv
```

Activate it using the command appropriate for your terminal.

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Git Bash on Windows:

```bash
source .venv/Scripts/activate
```

Install PyTorch and Torchvision separately. For the recorded CUDA environment, with a compatible NVIDIA driver:

```powershell
python -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
```

For other platforms, CPU-only installations or other CUDA versions, use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) to install compatible PyTorch and Torchvision builds.

```powershell
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

The first LPIPS evaluation may download pretrained AlexNet weights. A CUDA GPU is recommended for training and evaluation. Evaluation also supports `--device cpu`.

## 4. Reproducing the experiment

Run all commands from the repository root. The following commands use fresh output directories so the committed checkpoints and results are not overwritten. If a reproduction directory already contains a run, select another directory name.

### 4.1 Download and verify DIV2K

```powershell
python -m scripts.download_dataset --root-dir data/DIV2K
python -m scripts.verify_dataset --root-dir data/DIV2K
```

Alternatively, download and extract the four archives manually to the directory layout in Section 1. Use `--root-dir` on the relevant commands to point to a different dataset location.

### 4.2 Train from scratch (optional)

```powershell
python -m scripts.train --config configs/edsr_x4.yaml --device cuda --epochs 100 --batch-size 16 --num-workers 0 --save-dir runs/reproduction
```

Training produces `best_model.pth`, `latest_checkpoint.pth` and `training_history.csv` in the specified run directory. The supplied best model is sufficient to reproduce evaluation without training again. Training from scratch may yield small differences depending on the software and hardware environment.

### 4.3 Resume an interrupted reproduction run (optional)

```powershell
python -m scripts.train --config configs/edsr_x4.yaml --device cuda --epochs 100 --batch-size 16 --num-workers 0 --save-dir runs/reproduction --resume runs/reproduction/latest_checkpoint.pth
```

Resume from the checkpoint in the same output directory, using matching model and training settings. `--epochs` is the total target epoch count, not the number of additional epochs.

### 4.4 Evaluate all 100 validation images (RGB)

```powershell
python -m scripts.evaluate_baselines --device cuda --color rgb --save-count 0 --output-dir results/reproduction/bicubic
python -m scripts.evaluate --checkpoint checkpoints/best_model.pth --device cuda --color rgb --save-count 0 --output-dir results/reproduction/edsr
```

These commands use the submitted model. To evaluate a newly trained model instead, replace the checkpoint path with `runs/reproduction/best_model.pth` and choose new output directories.

### 4.5 Evaluate luminance (Y-channel PSNR and SSIM)

```powershell
python -m scripts.evaluate_baselines --device cuda --color y --save-count 0 --output-dir results/reproduction/bicubic_y
python -m scripts.evaluate --checkpoint checkpoints/best_model.pth --device cuda --color y --save-count 0 --output-dir results/reproduction/edsr_y
```

Each evaluation produces `per_image.csv` and `summary.csv`. LPIPS remains an RGB metric in Y-channel evaluation. `--save-count 0` disables additional generated images, not metric calculation.

### 4.6 Analyze the reproduced results

```powershell
python -m scripts.analyze_results --bicubic-dir results/reproduction/bicubic --edsr-dir results/reproduction/edsr --output-dir results/reproduction/analysis
python -m scripts.analyze_results --bicubic-dir results/reproduction/bicubic_y --edsr-dir results/reproduction/edsr_y --output-dir results/reproduction/analysis_y
```

Outputs include `per_image_gains.csv`, `gain_summary.csv` and `psnr_gain.png`. For PSNR/SSIM, a positive gain means EDSR minus Bicubic; for LPIPS, a positive gain means Bicubic minus EDSR (lower LPIPS is better).

### 4.7 Generate qualitative patch comparisons

```powershell
python -m scripts.make_patches --checkpoint checkpoints/best_model.pth --device cuda --output-dir results/reproduction/patches
```

The default selected regions include examples with both large and small PSNR gains. For other regions, use the script's `--image-id`, `--x`, `--y` and `--size` options (coordinates in HR pixels).

### 4.8 Run automated tests

```powershell
python -m pytest tests/ -v
```

The post-cleanup test suite passed all 45 tests. Three warnings about division by zero in PSNR are expected for identical images (MSE = 0). The one-image Bicubic CUDA smoke test also passed with LPIPS enabled.

Evaluation refuses to write to non-empty output directories without `--overwrite`. Use a separate output directory for limited runs (`--limit`), LPIPS-disabled runs (`--skip-lpips`) or nonstandard border settings. Such runs are not the final benchmark.

## 5. Evaluation protocol and results

Both local methods use the same 100 full DIV2K validation images, the same metric implementations and the following settings:

- Clamp predictions to [0, 1] and round prediction and reference to 8-bit values.
- Remove four HR pixels from each image border.
- Calculate PSNR and SSIM using scikit-image, with data range 1.0.
- Gaussian SSIM: 11-pixel window, sigma 1.5, population covariance (`use_sample_covariance=False`).
- LPIPS: AlexNet v0.1 with the pretrained ImageNet trunk and learned calibration layers; RGB inputs in [0, 1], `normalize=True`.
- Y-channel PSNR/SSIM: limited-range BT.601 luminance; LPIPS continues to use RGB.
- Average each metric equally across images.

The local Bicubic method uses PyTorch `F.interpolate(mode="bicubic", align_corners=False)` followed by clamping, rather than MATLAB `imresize`.

### 5.1 Locally measured RGB results

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Bicubic | 26.8081 | 0.7552 | 0.4115 |
| EDSR (ours) | **28.7893** | **0.8136** | **0.2807** |
| Mean improvement | +1.9812 | +0.0584 | 0.1309 lower |

EDSR improved all three RGB metrics on all 100 validation images. Improvements are rounded from the full-precision values in `results/analysis/gain_summary.csv`.

### 5.2 Locally measured Y-channel results

| Method | PSNR (dB) ↑ | SSIM ↑ |
|---|---:|---:|
| Bicubic | 28.2276 | 0.7775 |
| EDSR (ours) | **30.2489** | **0.8330** |
| Mean improvement | +2.0213 | +0.0555 |

EDSR improved both luminance metrics on all 100 images. The RGB LPIPS values are also recorded alongside these results; they are not Y-channel LPIPS measurements.

The original committed CSVs are the source for the above final evaluation values. The subsequent full evaluation audit reproduced very similar values, with minor numerical differences. The validation set is also used to select the best checkpoint, so these results are not an independent test-set estimate.

### 5.3 Published baselines (literature only)

The following values are reported in Lim et al. (2017), Table 3, for DIV2K validation ×4.

| Method | PSNR (dB) | SSIM | LPIPS |
|---|---:|---:|---:|
| Bicubic | 26.66 | 0.8521 | — |
| A+ | 27.70 | 0.8736 | — |
| SRCNN | 27.78 | 0.8753 | — |
| VDSR | 28.17 | 0.8841 | — |

A+, SRCNN and VDSR were not implemented or evaluated locally. Published numbers are contextual references, not matched-protocol local measurements. Differences in interpolation, color conversion, image borders, SSIM settings and evaluation subsets may affect comparability. In particular, our RGB SSIM does not exceed the published SSIM values above; a strict across-method superiority claim is not supported. Missing LPIPS values are not treated as zeros.

See `results/literature/lim_2017_table3.csv` and `results/literature/published_references_y.csv` for the published values and source/protocol notes. The latter also records additional literature results, including entries whose color space is unspecified.

### 5.4 Training curves and qualitative results

Training curves: [L1 loss](results/figures/training_curves/training_loss.png), [validation PSNR](results/figures/training_curves/validation_psnr.png), [validation SSIM](results/figures/training_curves/validation_ssim.png), [learning rate](results/figures/training_curves/learning_rate.png).

The curated comparisons show the LR input, Bicubic reconstruction, EDSR reconstruction and HR ground truth, with zoomed regions for visual comparison.

![Patch comparison 0821](results/figures/patches/0821_x380_y180.png)

![Patch comparison 0896](results/figures/patches/0896_x420_y360.png)

![Patch comparison 0829](results/figures/patches/0829_x1180_y700.png)

![Patch comparison 0866](results/figures/patches/0866_x1060_y1080.png)

## 6. Repository structure

```text
EDSR-X4-Deep-Learning-Project/
├── checkpoints/          # Best model weights and training history
├── configs/              # edsr_x4.yaml
├── results/
│   ├── analysis/         # RGB gains
│   ├── analysis_y/       # Y-channel gains
│   ├── evaluation/       # RGB and Y-channel per-image and summary CSVs
│   ├── figures/          # Training curves and selected patches
│   └── literature/       # Published reference values
├── scripts/
│   ├── analyze_results.py
│   ├── download_dataset.py
│   ├── evaluate.py
│   ├── evaluate_baselines.py
│   ├── make_patches.py
│   ├── train.py
│   └── verify_dataset.py
├── src/
│   ├── baselines/        # Bicubic interpolation
│   ├── datasets/         # Image pairs, preprocessing, augmentation
│   ├── evaluation/       # Metrics, evaluation, visualization
│   ├── models/           # EDSR, residual blocks, upsampling
│   ├── training/         # Training, optimization, checkpoints
│   └── utils/            # Logging and reproducibility
├── tests/
├── .gitignore
├── requirements.txt
├── AI_DISCLOSURE.md
└── README.md
```

`data/DIV2K/` is created during dataset preparation. Virtual environments, the dataset and temporary reproduction outputs are not tracked.

## 7. Team contributions

The project was organized into three complementary technical workstreams, with shared responsibilities for integration, review and reporting.

| Team member | Primary responsibility | Contributions |
|---|---|---|
| Mohammad Omar Sharieff | Research, Data Engineering and Methodology | Led the literature review, adapted and simplified the EDSR architecture to suit the project constraints, defined the baseline methods and evaluation methodology, and worked on dataset preparation and data engineering. Collaborated with Syed Fahad Ali on the model architecture. |
| Syed Fahad Ali | Model Implementation, Training and Optimization | Led the EDSR model implementation, integrated the project components, conducted preliminary testing, trained the model locally, and performed further training and implementation optimizations. |
| Kawtar Bidoukhach | Experimental Evaluation, Performance Analysis and Visualization | Collaborated on preliminary model testing and focused on quantitative performance evaluation, comparative baseline analysis, qualitative reconstruction assessment and experimental result visualization. |

All three team members contributed significantly to the report and participated in the manual review and inspection of AI-assisted code.

## 8. Generative AI disclosure

The team used ChatGPT to organize the project into implementation phases and assist with code development. AI-assisted code was extensively reviewed and inspected manually by all three team members before submission. The team is responsible for the implementation, experimental results and understanding of the submitted code.

See [AI_DISCLOSURE.md](AI_DISCLOSURE.md) for the code sections, nature of AI assistance and prompt records. The prompt records must be completed from the original conversations before submission.

## 9. References

1. Lim, B., Son, S., Kim, H., Nah, S., and Lee, K. M. (2017). Enhanced Deep Residual Networks for Single Image Super-Resolution. CVPR Workshops.
2. Timofte, R., De Smet, V., and Van Gool, L. (2014). A+: Adjusted Anchored Neighborhood Regression for Fast Super-Resolution. ACCV.
3. Dong, C., Loy, C. C., He, K., and Tang, X. (2016). Image Super-Resolution Using Deep Convolutional Networks. IEEE Transactions on Pattern Analysis and Machine Intelligence.
4. Kim, J., Lee, J. K., and Lee, K. M. (2016). Accurate Image Super-Resolution Using Very Deep Convolutional Networks. CVPR.
5. Shi, W., et al. (2016). Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network. CVPR.
6. Zhang, R., et al. (2018). The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. CVPR.
7. Additional literature: Anwar et al., A Deep Journey into Super-resolution: A Survey (arXiv:1904.07523); Bhardwaj et al., Collapsible Linear Blocks for Super-Efficient Super Resolution (arXiv:2103.09404).
