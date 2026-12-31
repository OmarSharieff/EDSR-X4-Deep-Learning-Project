"""Image quality metrics for one full RGB image pair at a time."""
from pathlib import Path

import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def prepare_images(sr, hr, border=4):
    if sr.shape != hr.shape or sr.ndim != 4 or sr.shape[:2] != (1, 3):
        raise ValueError("Expected matching (1, 3, H, W) tensors.")
    if not torch.isfinite(sr).all() or not torch.isfinite(hr).all():
        raise ValueError("Images contain non-finite values.")
    if border < 0 or min(sr.shape[-2:]) - 2 * border < 11:
        raise ValueError("Image too small for the selected border and SSIM.")
    sr = (sr.detach().clamp(0, 1) * 255).round() / 255
    hr = (hr.detach().clamp(0, 1) * 255).round() / 255
    if border:
        sr = sr[:, :, border:-border, border:-border]
        hr = hr[:, :, border:-border, border:-border]
    return sr, hr


def to_numpy(image, color="rgb"):
    image = image[0].permute(1, 2, 0).cpu().numpy()
    if color == "y":
        return (16 + 65.481 * image[..., 0] + 128.553 * image[..., 1]
                + 24.966 * image[..., 2]) / 255
    if color != "rgb":
        raise ValueError("color must be rgb or y")
    return image


def _load_lpips_alex_weights(model, path, torch_module=torch):
    """Load only the five expected LPIPS AlexNet calibration layers.

    The AlexNet trunk is initialized from torchvision ImageNet weights by
    LPIPS itself. The package checkpoint supplies the learned 1x1 calibration
    layers. Missing or unexpected calibration keys are treated as errors.
    """
    state = torch_module.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise RuntimeError("LPIPS calibration checkpoint is not a state dictionary.")
    expected = {
        key for key in model.state_dict()
        if key.startswith(("lin0.", "lin1.", "lin2.", "lin3.", "lin4."))
    }
    supplied = {key for key in state if key.startswith(("lin0.", "lin1.", "lin2.", "lin3.", "lin4."))}
    missing = expected - supplied
    unexpected = supplied - expected
    if missing or unexpected:
        raise RuntimeError(
            "LPIPS AlexNet calibration weights do not match this package version. "
            f"Missing: {sorted(missing)}; unexpected: {sorted(unexpected)}"
        )
    for key in expected:
        if state[key].shape != model.state_dict()[key].shape:
            raise RuntimeError(
                f"LPIPS calibration tensor shape mismatch for {key}: "
                f"{tuple(state[key].shape)} != {tuple(model.state_dict()[key].shape)}"
            )
    incompatible = model.load_state_dict(state, strict=False)
    unexpected_after_load = set(incompatible.unexpected_keys)
    if unexpected_after_load:
        raise RuntimeError(f"Unexpected LPIPS checkpoint keys: {sorted(unexpected_after_load)}")
    loaded = set(state)
    if not expected.issubset(loaded):
        raise RuntimeError("Not all LPIPS calibration layers were loaded.")
    return sorted(expected)


class ImageMetrics:
    def __init__(self, device="cpu", border=4, color="rgb", use_lpips=True):
        if border < 0:
            raise ValueError("border cannot be negative")
        if color not in ("rgb", "y"):
            raise ValueError("color must be rgb or y")
        self.device = device
        self.border = border
        self.color = color
        self.perceptual_model = None
        self.lpips_calibration_keys = []
        if use_lpips:
            import lpips
            model = lpips.LPIPS(
                net="alex", version="0.1", pretrained=False, pnet_rand=False
            )
            path = Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"
            self.lpips_calibration_keys = _load_lpips_alex_weights(model, path)
            self.perceptual_model = model.to(device).eval()

    @torch.no_grad()
    def calculate(self, sr, hr):
        sr, hr = prepare_images(sr, hr, self.border)
        a, b = to_numpy(sr, self.color), to_numpy(hr, self.color)
        scores = {
            "psnr": float(peak_signal_noise_ratio(b, a, data_range=1.0)),
            "ssim": float(structural_similarity(
                b, a, data_range=1.0,
                channel_axis=-1 if self.color == "rgb" else None,
                gaussian_weights=True, sigma=1.5,
                use_sample_covariance=False, win_size=11,
            )),
            "lpips": None,
        }
        if self.perceptual_model is not None:
            if min(sr.shape[-2:]) < 64:
                raise ValueError("Use at least 64 pixels per side for LPIPS.")
            # LPIPS is always evaluated on RGB, including --color y runs.
            scores["lpips"] = self.perceptual_model(
                sr.to(self.device), hr.to(self.device), normalize=True
            ).item()
        return scores
