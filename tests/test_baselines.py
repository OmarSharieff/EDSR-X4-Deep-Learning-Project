import torch
from src.baselines import bicubic_upscale


def test_bicubic_shape():
    assert bicubic_upscale(torch.rand(2, 3, 8, 12)).shape == (2, 3, 32, 48)


def test_bicubic_constant():
    x = torch.full((1, 3, 8, 12), 0.5)
    torch.testing.assert_close(bicubic_upscale(x), torch.full((1, 3, 32, 48), 0.5))


def test_bicubic_range():
    x = bicubic_upscale(torch.rand(1, 3, 8, 12))
    assert x.min() >= 0 and x.max() <= 1
