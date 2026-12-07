
"""Tests for the DIV2K data pipeline."""

import numpy as np
import pytest
import torch

from PIL import Image

from src.datasets.preprocessing import (
    align_pair,
    random_crop_pair,
    image_to_tensor,
    find_image_pairs
)

from src.datasets.div2k import create_dataloaders


def make_pair():
    """
    Create a synthetic LR-HR image pair.

    Repeated pixels allow us to verify whether
    the LR and HR crops remain aligned.
    """

    rng = np.random.default_rng(42)

    lr = rng.integers(
        0,
        256,
        size=(48, 52, 3),
        dtype=np.uint8
    )

    hr = lr.repeat(
        4, axis=0
    ).repeat(
        4, axis=1
    )

    return lr, hr


def test_crop_alignment():

    lr, hr = make_pair()

    lr_patch, hr_patch = random_crop_pair(
        lr,
        hr,
        patch_size=40,
        scale=4
    )

    # Check patch dimensions.
    assert lr_patch.shape == (40, 40, 3)
    assert hr_patch.shape == (160, 160, 3)

    # Check that both crops represent the same region.
    np.testing.assert_array_equal(
        lr_patch,
        hr_patch[::4, ::4]
    )


def test_border_alignment():

    lr, hr = make_pair()

    # Add extra bottom and right border pixels.
    extra = np.pad(
        hr,
        ((0, 2), (0, 3), (0, 0))
    )

    _, aligned = align_pair(lr, extra)

    np.testing.assert_array_equal(
        hr,
        aligned
    )

    # An HR image that is too small must raise an error.
    with pytest.raises(ValueError):

        align_pair(lr, hr[:-1])


def test_tensor_conversion():

    # Create an entirely white RGB image.
    image = np.full(
        (40, 40, 3),
        255,
        dtype=np.uint8
    )

    tensor = image_to_tensor(image)

    # Check shape, datatype and normalized values.
    assert tensor.shape == (3, 40, 40)
    assert tensor.dtype == torch.float32
    assert torch.all(tensor == 1)


def test_loaders(tmp_path):
    """
    Create a temporary miniature dataset.

    This test does not require the real DIV2K dataset.
    """

    lr, hr = make_pair()

    splits = [
        ("train", "0001"),
        ("valid", "0801")
    ]

    for split, image_id in splits:

        lr_dir = (
            tmp_path
            / f"DIV2K_{split}_LR_bicubic"
            / "X4"
        )

        hr_dir = (
            tmp_path
            / f"DIV2K_{split}_HR"
        )

        lr_dir.mkdir(parents=True)
        hr_dir.mkdir(parents=True)

        # Save temporary synthetic images.
        Image.fromarray(lr).save(
            lr_dir / f"{image_id}x4.png"
        )

        Image.fromarray(hr).save(
            hr_dir / f"{image_id}.png"
        )

    # Initialize both DataLoaders.
    train, valid = create_dataloaders(
        tmp_path,
        batch_size=2
    )

    assert len(train.dataset) == 20
    assert len(valid.dataset) == 1

    # Verify training batches.
    lr_batch, hr_batch = next(iter(train))

    assert lr_batch.shape == (2, 3, 40, 40)
    assert hr_batch.shape == (2, 3, 160, 160)

    # Verify correspondence after augmentation.
    assert torch.equal(
        lr_batch,
        hr_batch[:, :, ::4, ::4]
    )

    # Verify full validation images.
    lr_full, hr_full = next(iter(valid))

    assert lr_full.shape == (1, 3, 48, 52)
    assert hr_full.shape == (1, 3, 192, 208)

    assert valid.dataset.image_ids == ["0801"]

    # Remove the HR image to test error handling.
    missing_file = (
        tmp_path
        / "DIV2K_train_HR"
        / "0001.png"
    )

    missing_file.unlink()

    with pytest.raises(ValueError):

        find_image_pairs(tmp_path, "train")
