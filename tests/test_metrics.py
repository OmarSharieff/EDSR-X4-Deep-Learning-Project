import math
import pytest
import torch

from src.evaluation.metrics import ImageMetrics, prepare_images, _load_lpips_alex_weights


def test_identical():
    image = torch.rand(1, 3, 32, 32)
    scores = ImageMetrics(use_lpips=False).calculate(image, image)
    assert math.isinf(scores["psnr"])
    assert scores["ssim"] == pytest.approx(1)


def test_different():
    a = torch.zeros(1, 3, 32, 32)
    b = torch.ones_like(a)
    scores = ImageMetrics(use_lpips=False).calculate(a, b)
    assert scores["psnr"] == pytest.approx(0)
    assert scores["ssim"] < 0.01


def test_border():
    a = torch.zeros(1, 3, 32, 32)
    b = a.clone()
    b[:, :, :4] = 1
    assert math.isinf(ImageMetrics(use_lpips=False).calculate(a, b)["psnr"])


def test_shape_error():
    with pytest.raises(ValueError):
        prepare_images(torch.zeros(1, 3, 32, 32), torch.zeros(1, 3, 31, 32))


def test_y_channel():
    a = torch.rand(1, 3, 32, 32)
    assert ImageMetrics(color="y", use_lpips=False).calculate(a, a)["ssim"] == pytest.approx(1)


def test_lpips_calibration_loader_rejects_missing_key():
    class FakeModel:
        def state_dict(self):
            return {f"lin{i}.weight": torch.zeros(1) for i in range(5)}
        def load_state_dict(self, state, strict=False):
            class Result:
                unexpected_keys = []
            return Result()

    class FakeTorch:
        @staticmethod
        def load(path, map_location=None, weights_only=None):
            return {f"lin{i}.weight": torch.zeros(1) for i in range(4)}

    with pytest.raises(RuntimeError, match="Missing"):
        _load_lpips_alex_weights(FakeModel(), "unused", FakeTorch())


def test_lpips_calibration_loader_checks_shapes():
    class FakeModel:
        def state_dict(self):
            return {f"lin{i}.weight": torch.zeros(1) for i in range(5)}
        def load_state_dict(self, state, strict=False):
            class Result:
                unexpected_keys = []
            return Result()

    class FakeTorch:
        @staticmethod
        def load(path, map_location=None, weights_only=None):
            return {f"lin{i}.weight": torch.zeros(2 if i == 2 else 1) for i in range(5)}

    with pytest.raises(RuntimeError, match="shape mismatch"):
        _load_lpips_alex_weights(FakeModel(), "unused", FakeTorch())
