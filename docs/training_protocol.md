# Phase 5 — Pipeline integration

The existing DIV2K dataset, EDSR architecture and Phase 4 evaluation modules are unchanged. This phase connects them to an L1 loss, Adam optimizer, StepLR scheduler, validation and checkpoint management.

## Run locally from the repository root

Activate your environment and install the existing requirements. Use the main YAML, not the Phase 2 smoke_test.yaml (which does not contain a complete training configuration).

```powershell
python -m pytest tests/test_training.py tests/test_checkpoint.py -v
python -m scripts.train --device cpu --epochs 1 --batch-size 2 --max-train-batches 2 --max-valid-images 1 --save-dir checkpoints/smoke
```

This runs two optimizer updates and evaluates the first full validation image. The smoke model is not a scientific result. On a machine with CUDA, replace `--device cpu` with `--device cuda`. Use `--root-dir` if DIV2K is elsewhere.

```powershell
python -m scripts.train --device cpu --epochs 2 --batch-size 2 --max-train-batches 2 --max-valid-images 1 --save-dir checkpoints/smoke --resume checkpoints/smoke/latest_checkpoint.pth
python -m scripts.evaluate --checkpoint checkpoints/smoke/best_model.pth --device cpu --limit 1 --skip-lpips --save-count 1 --output-dir results/evaluation/edsr_smoke
```

Resume restores the latest completed epoch, Adam's statistics, the learning rate, the best model and history. `--epochs` is the total target epoch number, not additional epochs. The smoke limits, batch size and other experiment settings must match the initial run. To repeat a new smoke test use a new save directory rather than overwriting existing results. The model uses the full 16-block architecture even for the local smoke test; the automated integration test uses a smaller configuration only to keep the test fast.

## Checkpoints

- `latest_checkpoint.pth`: model, optimizer, scheduler, completed epoch, best validation PSNR, best model weights, training history, configuration and run signature. Resume from this file, not from `best_model.pth`.
- `best_model.pth`: inference-only state dictionary from the epoch with highest mean validation RGB PSNR. The existing evaluation script can load it directly.
- `training_history.csv`: per-epoch training L1, validation PSNR and SSIM, and learning rate used for that epoch. These two derived files can be regenerated from latest_checkpoint.pth on resume.

Files are written to a temporary path and then replaced, at epoch boundaries only. Interrupted epochs must be repeated. Save to a persistent drive for Colab; network-mounted storage can still fail, so keep periodic independent backups. Do not have two people write to the same run directory simultaneously. Only load trusted checkpoints. Use the same code revision, dataset and experiment settings across teammates. Dataset paths and worker counts can be changed for a handover; image IDs and model/training settings are checked on resume, but file content is not hashed. The seeds are set per epoch; cross-device bitwise reproducibility is not guaranteed.

## Full training (Phase 6)

Use a GPU and the main config. The target is 100 epochs (1000 batches/epoch at batch size 16), starting at 1e-4 and halving after epoch 50. This is a proposed budget, not the original paper's update-based schedule. Start with one full epoch to measure runtime and memory before committing to a target; keep the same output directory and use resume with a higher total target. Keep batch size and sampling settings fixed across handovers. Do not resume a smoke run for the main experiment. For a first full run locally on a CUDA device:

```bash
python -m scripts.train --device cuda --epochs 1
python -m scripts.train --device cuda --epochs 100 --resume checkpoints/latest_checkpoint.pth
```

The Colab notebook gives equivalent commands with persistent Google Drive checkpoint storage. Use the full config, no smoke limits, and choose a batch size that fits memory before starting the main experiment. If reducing batch size, use the same override on all later resume commands. FP32 training is used; AMP is not implemented. Full-image validation may use significant GPU memory and time. No real GPU or DIV2K run has been verified in the generated package.

## Evaluation protocol

During training, validate on all 100 full validation images with Phase 4 RGB PSNR/SSIM, 8-bit quantization and a four-pixel HR border crop. LPIPS is intentionally disabled during training to reduce cost. The highest mean RGB PSNR selects the checkpoint. This uses the validation set for checkpoint selection; the reported validation metrics are not independent test-set results.

After training, evaluate the best model using the same options as the completed bicubic runs:

```bash
python -m scripts.evaluate --checkpoint checkpoints/best_model.pth --save-count 10
python -m scripts.evaluate --checkpoint checkpoints/best_model.pth --color y --output-dir results/evaluation/edsr_y
python -m scripts.generate_figures
python -m scripts.generate_figures --bicubic results/evaluation/bicubic_y/summary.csv --edsr results/evaluation/edsr_y/summary.csv --output results/metrics/comparison_results_y.csv
```

If checkpoints are stored externally, use their actual paths. Final LPIPS runs on RGB for both protocols. Published A+/VDSR numbers remain separately labeled; matching exact literature protocols has not been independently established. The smoke scores must not be used in the report.
