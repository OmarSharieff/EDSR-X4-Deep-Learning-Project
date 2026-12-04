'''
The original paper uses random horizontal flips and rotations in multiples of 90 degrees. We will follow that methodology.
'''


"""Paired data augmentation for super-resolution."""

import random
import numpy as np


def augment_pair(lr, hr):
    """
    Apply identical random transformations to
    the LR and HR images.

    Transformations:
    1. Random horizontal flip.
    2. Random rotation by 0, 90, 180 or 270 degrees.
    """

    # Horizontal flip with a 50% probability.
    if random.random() < 0.5:

        lr = np.flip(lr, axis=1)
        hr = np.flip(hr, axis=1)

    # Choose the rotation once for both images.
    # 0 = 0 degrees
    # 1 = 90 degrees
    # 2 = 180 degrees
    # 3 = 270 degrees

    k = random.randint(0, 3)

    lr = np.rot90(lr, k, axes=(0, 1))
    hr = np.rot90(hr, k, axes=(0, 1))

    # Return independent, contiguous arrays.
    return lr.copy(), hr.copy()
