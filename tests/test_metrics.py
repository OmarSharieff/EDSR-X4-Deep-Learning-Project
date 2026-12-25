import math
import pytest
import torch
from src.evaluation.metrics import ImageMetrics, prepare_images


def test_identical():
    image = torch.rand(1, 3, 32, 32)
    scores = ImageMetrics(use_lpips=False).calculate(image, image)
    assert math.isinf(scores['psnr'])
    assert scores['ssim'] == pytest.approx(1)


def test_different():
    a = torch.zeros(1, 3, 32, 32)
    b = torch.ones_like(a)
    scores = ImageMetrics(use_lpips=False).calculate(a, b)
    assert scores['psnr'] == pytest.approx(0)
    assert scores['ssim'] < 0.01


def test_border():
    a = torch.zeros(1, 3, 32, 32)
    b = a.clone()
    b[:, :, :4] = 1
    assert math.isinf(ImageMetrics(use_lpips=False).calculate(a, b)['psnr'])


def test_shape_error():
    with pytest.raises(ValueError):
        prepare_images(torch.zeros(1, 3, 32, 32), torch.zeros(1, 3, 31, 32))


def test_y_channel():
    a = torch.rand(1, 3, 32, 32)
    assert ImageMetrics(color='y', use_lpips=False).calculate(a, a)['ssim'] == pytest.approx(1)
