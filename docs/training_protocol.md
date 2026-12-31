# Training protocol and completed experiment

The completed experiment trains the EDSR-baseline ×4 model from scratch on DIV2K training pairs. The model uses 16 residual blocks, 64 feature channels, 40×40 LR patches paired with 160×160 HR patches, 20 sampled patches per training image, paired augmentation, L1 loss, Adam, batch size 16, and an initial learning rate of 1e-4. The StepLR schedule halves the learning rate after every 50 epochs. The recorded experiment completed 100 epochs.

The best inference checkpoint is selected by mean validation RGB PSNR over the 100 full validation images. The best checkpoint is from epoch 96. The latest resumable checkpoint records the final epoch 100 state, optimizer, scheduler, history, best model weights, configuration, and run signature.

Training validation uses RGB PSNR/SSIM and does not calculate LPIPS. LPIPS is reserved for final evaluation. The validation set is used for checkpoint selection; therefore, validation scores are not an independent test-set estimate.

## Reproduce training in a separate directory

Do not overwrite the submitted checkpoints. Use a new directory:

```powershell
python -m scripts.train --config configs/edsr_x4.yaml --save-dir runs/reproduction
```

The repository's main training command refuses to overwrite an existing run directory. Resume only from that run's `latest_checkpoint.pth`, using the same model and training settings.

The submitted checkpoints are included for inference and evaluation. Reproducing the full 100-epoch run requires the DIV2K dataset and a compatible compute environment.
