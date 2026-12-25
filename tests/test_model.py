
"""Architecture tests for the EDSR model."""

import pytest
import torch

from torch import nn

from src.models import (
    EDSR,
    ResidualBlock,
    Upsampler,
    build_model
)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 3, 40, 40),
        (2, 3, 8, 12)
    ]
)
def test_output_shape(shape):

    model = EDSR().eval()

    # Generate a random LR input.
    lr = torch.rand(*shape)

    with torch.no_grad():
        sr = model(lr)

    # Verify x4 output resolution.
    assert sr.shape == (
        shape[0],
        3,
        shape[2] * 4,
        shape[3] * 4
    )

    assert torch.isfinite(sr).all()


def test_residual_identity():

    block = ResidualBlock(num_features=8)

    # Set convolution weights and biases to zero.
    for parameter in block.parameters():
        nn.init.zeros_(parameter)

    x = torch.rand(1, 8, 5, 7)

    output = block(x)

    # If F(x) = 0, the residual block
    # should return the original input.
    assert torch.equal(output, x)


def test_upsampler():

    upsampler = Upsampler(num_features=8)

    x = torch.rand(1, 8, 5, 7)

    output = upsampler(x)

    assert output.shape == (1, 8, 20, 28)


def test_architecture():

    model = EDSR()

    # Count residual blocks.
    blocks = sum(
        isinstance(module, ResidualBlock)
        for module in model.modules()
    )

    assert blocks == 16

    # Count Pixel Shuffle operations.
    shuffles = sum(
        isinstance(module, nn.PixelShuffle)
        for module in model.modules()
    )

    assert shuffles == 2

    # Ensure no batch normalization is present.
    assert not any(
        isinstance(module, nn.BatchNorm2d)
        for module in model.modules()
    )

    # Verify exact number of trainable parameters.
    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert parameters == 1517571


def test_gradients():

    model = EDSR()

    lr = torch.rand(1, 3, 8, 8)

    sr = model(lr)

    hr = torch.rand_like(sr)

    # Calculate reconstruction loss.
    criterion = nn.L1Loss()

    loss = criterion(sr, hr)

    # Perform backpropagation.
    loss.backward()

    # Verify that every trainable parameter
    # receives a valid gradient.
    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()

    # Verify that gradients reach the first layer.
    assert model.head.weight.grad.abs().sum() > 0


def test_save_load(tmp_path):

    model = EDSR().eval()

    path = tmp_path / "model.pth"

    # Save the model state.
    torch.save(model.state_dict(), path)

    # Create a new model.
    restored = EDSR().eval()

    # Load the saved weights.
    restored.load_state_dict(
        torch.load(path, weights_only=True)
    )

    x = torch.rand(1, 3, 8, 8)

    with torch.no_grad():

        original_output = model(x)

        restored_output = restored(x)

    # Both models should produce identical
    # predictions within numerical tolerance.
    torch.testing.assert_close(
        original_output,
        restored_output
    )


def test_config():

    config = {
        "model": {
            "name": "EDSR-baseline",
            "scale": 4,
            "num_res_blocks": 16,
            "num_features": 64
        }
    }

    model = build_model(config)

    # 16 residual blocks + 1 convolution.
    assert len(model.body) == 17
