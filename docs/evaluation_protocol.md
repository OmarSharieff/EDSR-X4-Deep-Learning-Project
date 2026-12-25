# Phase 4 evaluation protocol

Evaluate all 100 DIV2K validation pairs, x4, batch size 1, no augmentation or patch inference. Clamp and round both images to 8-bit, crop 4 HR pixels from each edge, and calculate per-image PSNR and Gaussian SSIM (11-pixel window, sigma 1.5, population covariance). Average scores equally over images. Default RGB; use `--color y` for limited-range luminance PSNR/SSIM. LPIPS always uses cropped RGB, original LPIPS AlexNet v0.1 with normalize=True. No resizing for metrics. First LPIPS use may require internet to download pretrained weights. Use identical settings for all locally measured methods. Published values from Lim et al. (2017), Table 3, are separate references; exact demo-code conventions are not independently verified. A+ and VDSR are not reimplemented. Missing LPIPS is unverified, not zero. Bicubic uses PyTorch interpolation, which need not exactly match MATLAB. Final scores require trained weights and all 100 images, with LPIPS enabled.

## Run from repository root

```bash
python -m pytest tests/test_metrics.py tests/test_baselines.py -v
python -m scripts.evaluate_baselines --limit 2 --skip-lpips --output-dir results/evaluation/smoke
python -m scripts.evaluate_baselines
python -m scripts.evaluate --checkpoint checkpoints/best_model.pth
python -m scripts.generate_figures
```

Use `--root-dir` for external datasets, `--device cpu` if necessary, and separate output folders for alternative protocols. `--skip-lpips` and `--limit` are debugging options only. Full-image EDSR inference may need substantial GPU memory. If it fails, try CPU or document a verified tiled inference implementation in a later phase; do not resize validation images. Saved figures include a common center crop; choose informative texture regions for the report. Reference comparison: https://openaccess.thecvf.com/content_cvpr_2017_workshops/w12/html/Lim_Enhanced_Deep_Residual_CVPR_2017_paper.html
