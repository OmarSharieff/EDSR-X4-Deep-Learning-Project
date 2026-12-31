"""Image quality metrics for one full RGB image pair at a time."""
from pathlib import Path
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def prepare_images(sr, hr, border=4):
    # Reject mismatched shapes instead of resizing ground truth.
    if sr.shape != hr.shape or sr.ndim != 4 or sr.shape[:2] != (1, 3):
        raise ValueError('Expected matching (1, 3, H, W) tensors.')
    if not torch.isfinite(sr).all() or not torch.isfinite(hr).all():
        raise ValueError('Images contain non-finite values.')
    if border < 0 or min(sr.shape[-2:]) - 2 * border < 11:
        raise ValueError('Image too small for the selected border and SSIM.')
    # Quantize both to 8-bit intensities for consistent saved-image evaluation.
    sr = (sr.detach().clamp(0, 1) * 255).round() / 255
    hr = (hr.detach().clamp(0, 1) * 255).round() / 255
    if border:
        sr = sr[:, :, border:-border, border:-border]
        hr = hr[:, :, border:-border, border:-border]
    return sr, hr


def to_numpy(image, color='rgb'):
    # Convert NCHW to HWC, or to MATLAB-style limited-range luminance.
    image = image[0].permute(1, 2, 0).cpu().numpy()
    if color == 'y':
        return (16 + 65.481 * image[..., 0] + 128.553 * image[..., 1]
                + 24.966 * image[..., 2]) / 255
    if color != 'rgb':
        raise ValueError('color must be rgb or y')
    return image


class ImageMetrics:
    def __init__(self, device='cpu', border=4, color='rgb', use_lpips=True):
        self.device = device
        self.border = border
        self.color = color
        self.perceptual_model = None
        if use_lpips:
            # Initialize once, not once per image. First use may download weights.
            import lpips
            # The weights file shipped with lpips uses an old format that recent
            # PyTorch versions refuse by default, so we load it ourselves.
            # weights_only=False is safe here: the file comes from the lpips package.
            model = lpips.LPIPS(net='alex', version='0.1', pretrained=False, pnet_rand=False)
            path = Path(lpips.__file__).parent / 'weights' / 'v0.1' / 'alex.pth'
            weights = torch.load(path, map_location='cpu', weights_only=False)
            model.load_state_dict(weights, strict=False)
            self.perceptual_model = model.to(device).eval()

    @torch.no_grad()
    def calculate(self, sr, hr):
        sr, hr = prepare_images(sr, hr, self.border)
        a, b = to_numpy(sr, self.color), to_numpy(hr, self.color)
        scores = {
            'psnr': float(peak_signal_noise_ratio(b, a, data_range=1.0)),
            'ssim': float(structural_similarity(b, a, data_range=1.0,
                          channel_axis=-1 if self.color == 'rgb' else None,
                          gaussian_weights=True, sigma=1.5,
                          use_sample_covariance=False, win_size=11)),
            'lpips': None,
        }
        if self.perceptual_model is not None:
            # LPIPS always uses RGB. normalize=True maps [0,1] to [-1,1].
            if min(sr.shape[-2:]) < 64:
                raise ValueError('Use at least 64 pixels per side for LPIPS.')
            scores['lpips'] = self.perceptual_model(
                sr.to(self.device), hr.to(self.device), normalize=True).item()
        return scores
