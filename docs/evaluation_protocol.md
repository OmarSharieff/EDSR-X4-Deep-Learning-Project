# Final evaluation protocol

## Locally measured results

All locally measured results use the same DIV2K validation image IDs and the same project metric implementation. The evaluation pipeline performs full-image ×4 inference (not patch inference), clamps predictions to [0,1], rounds prediction and reference to 8-bit values, removes four HR pixels from each image border, and averages per-image metrics equally.

- RGB PSNR and Gaussian SSIM are the primary local metrics.
- SSIM uses an 11-pixel window, sigma 1.5, and population covariance (`use_sample_covariance=False`).
- LPIPS uses AlexNet v0.1 with the package's learned calibration layers and ImageNet-pretrained AlexNet trunk. Inputs are RGB in [0,1] with `normalize=True`.
- `--color y` computes limited-range BT.601 luminance PSNR/SSIM using the coefficients implemented in `src/evaluation/metrics.py`. LPIPS remains RGB in this mode.
- Bicubic uses PyTorch `F.interpolate(mode="bicubic", align_corners=False)`, not MATLAB's imresize implementation.

Do not describe the Y-channel LPIPS field as a Y-only metric. It is the same RGB LPIPS result recorded alongside Y-channel PSNR/SSIM.

## Published literature values

Published values are reported in a separate literature table and must not be presented as locally re-evaluated results. Values from different papers may use different color conversion, image border, interpolation, quantization, SSIM, and benchmark conventions. The exact metric implementation for the Lim et al. (2017) Table 3 values has not been reproduced here. Treat those values as contextual references, not a strict apples-to-apples numerical comparison.

A+ and VDSR were not reimplemented in this project. No LPIPS values are available for the cited published references in the repository; leave these cells blank rather than treating missing values as zero.

## Commands

Run a full RGB Bicubic evaluation:

```powershell
python -m scripts.evaluate_baselines
```

Run a full RGB EDSR evaluation:

```powershell
python -m scripts.evaluate --checkpoint checkpoints/best_model.pth
```

Run Y-channel PSNR/SSIM (LPIPS remains RGB):

```powershell
python -m scripts.evaluate_baselines --color y --output-dir results/evaluation/bicubic_y
python -m scripts.evaluate --checkpoint checkpoints/best_model.pth --color y --output-dir results/evaluation/edsr_y
```

Run per-image analysis:

```powershell
python -m scripts.analyze_results --bicubic-dir results/evaluation/bicubic --edsr-dir results/evaluation/edsr --output-dir results/analysis
```

Limited or LPIPS-disabled runs are debugging only and must use an explicit separate output directory. Existing non-empty output directories are protected; use `--overwrite` only when intentionally replacing their contents. Never use smoke-test results in the final report.
