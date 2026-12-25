"""Classical bicubic x4 interpolation."""

from torch.nn import functional as F

def bicubic_upscale(lr, scale=4):

    return F.interpolate(
        lr,
        scale_factor=scale,
        mode="bicubic",
        align_corners=False
    ).clamp(0, 1)