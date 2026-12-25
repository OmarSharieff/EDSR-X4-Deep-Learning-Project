"""One training epoch and one full-image validation pass."""
from itertools import islice
from statistics import mean
import torch
from tqdm import tqdm


def train_one_epoch(model, loader, criterion, optimizer, device, max_batches=None):
    model.train()
    loss_sum = 0.0
    sample_count = 0
    count = len(loader) if max_batches is None else min(len(loader), max_batches)

    for lr, hr in tqdm(islice(loader, count), total=count, desc='Training'):
        lr, hr = lr.to(device), hr.to(device)
        # Gradients accumulate in PyTorch unless we clear them first.
        optimizer.zero_grad()
        sr = model(lr)
        if sr.shape != hr.shape:
            raise ValueError('The predicted and target image shapes differ.')
        # Do not clamp the model prediction during training.
        loss = criterion(sr, hr)
        if not torch.isfinite(loss):
            raise ValueError('Training loss is not finite.')
        loss.backward()
        optimizer.step()
        # Weight the batch mean by its sample count (last batch may be smaller).
        loss_sum += loss.item() * lr.shape[0]
        sample_count += lr.shape[0]

    if sample_count == 0:
        raise ValueError('No training samples processed.')
    return loss_sum / sample_count


@torch.inference_mode()
def validate(model, loader, metrics, device, max_images=None):
    # Use full validation images, not random training patches.
    model.eval()
    psnr_scores, ssim_scores = [], []
    count = len(loader) if max_images is None else min(len(loader), max_images)

    for lr, hr in tqdm(islice(loader, count), total=count, desc='Validation'):
        lr, hr = lr.to(device), hr.to(device)
        sr = model(lr)
        # Phase 4 metrics already clamp, quantize and shave the border.
        scores = metrics.calculate(sr, hr)
        psnr_scores.append(scores['psnr'])
        ssim_scores.append(scores['ssim'])

    if not psnr_scores:
        raise ValueError('No validation images processed.')
    return mean(psnr_scores), mean(ssim_scores)
