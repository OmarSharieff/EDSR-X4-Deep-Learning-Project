
"""Tests for paired image augmentation."""

from unittest.mock import patch

import numpy as np
import pytest

from src.datasets.augmentation import augment_pair


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("rotation", [0, 1, 2, 3])
def test_paired_augmentation(flip, rotation):

    # Create a synthetic LR image.
    lr = np.arange(
        60,
        dtype=np.uint8
    ).reshape(4, 5, 3)

    # Create a corresponding synthetic HR image.
    hr = lr.repeat(
        4, axis=0
    ).repeat(
        4, axis=1
    )

    # Force specific random choices so we can test
    # every possible augmentation combination.

    with patch(
        "src.datasets.augmentation.random.random",
        return_value=0.1 if flip else 0.9
    ):

        with patch(
            "src.datasets.augmentation.random.randint",
            return_value=rotation
        ):

            lr_aug, hr_aug = augment_pair(lr, hr)

    # Calculate the expected LR transformation.
    expected = lr

    if flip:

        expected = np.flip(expected, axis=1)

    expected = np.rot90(
        expected,
        rotation,
        axes=(0, 1)
    )

    # Verify that the correct transformation occurred.
    np.testing.assert_array_equal(
        lr_aug,
        expected
    )

    # Verify that HR and LR remain aligned.
    np.testing.assert_array_equal(
        lr_aug,
        hr_aug[::4, ::4]
    )
