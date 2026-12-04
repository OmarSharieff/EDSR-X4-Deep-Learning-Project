'''
This file is responsible for matching images, loading RGB images, handling dimension mismatches, extracting corresponding patches and converting images into PyTorch tensors.
'''


"""Helper functions for loading and preparing paired images."""

from pathlib import Path
import random

import numpy as np
import torch
from PIL import Image


def find_image_pairs(root_dir, split, scale=4):
    """
    Find and match low-resolution and high-resolution images.

    split: 'train' or 'valid'
    Returns: A list of (LR path, HR path) pairs.
    """

    if split not in ("train", "valid"):
        raise ValueError("split must be train or valid")

    root = Path(root_dir)

    # Construct paths to the LR and HR folders.
    lr_dir = root / f"DIV2K_{split}_LR_bicubic" / f"X{scale}"
    hr_dir = root / f"DIV2K_{split}_HR"

    # Make sure both folders exist.
    if not lr_dir.is_dir() or not hr_dir.is_dir():
        raise FileNotFoundError(
            f"Missing dataset folders: {lr_dir}, {hr_dir}"
        )

    # Find all PNG images.
    lr_files = sorted(lr_dir.glob("*.png"))
    hr_files = sorted(hr_dir.glob("*.png"))

    suffix = f"x{scale}"

    # Match LR filenames to their image IDs.
    # Example: 0001x4.png -> 0001
    lr_by_id = {}

    for path in lr_files:

        if not path.stem.endswith(suffix):
            raise ValueError(
                f"Unexpected LR filename: {path.name}"
            )

        image_id = path.stem[:-len(suffix)]
        lr_by_id[image_id] = path

    # HR filenames already contain the image ID.
    # Example: 0001.png -> 0001
    hr_by_id = {
        path.stem: path for path in hr_files
    }

    # Make sure every LR image has an HR counterpart.
    if not lr_by_id or lr_by_id.keys() != hr_by_id.keys():
        raise ValueError(
            "Empty dataset or unmatched image IDs"
        )

    image_pairs = []

    for image_id in sorted(lr_by_id):

        image_pairs.append(
            (lr_by_id[image_id], hr_by_id[image_id])
        )

    return image_pairs


def load_rgb(path):
    """
    Load an image as an RGB NumPy array.

    Output format: (Height, Width, Channels)
    Pixel range: 0 to 255
    """

    with Image.open(path) as image:

        image = image.convert("RGB")
        image = np.array(image)

    return image


def align_pair(lr, hr, scale=4):
    """
    Ensure HR dimensions are exactly scale times
    the LR dimensions.
    """

    height, width = lr.shape[:2]

    target_h = height * scale
    target_w = width * scale

    extra_h = hr.shape[0] - target_h
    extra_w = hr.shape[1] - target_w

    # Allow only a small border remainder caused
    # by dimensions not divisible by the scale.
    if not (
        0 <= extra_h < scale
        and 0 <= extra_w < scale
    ):
        raise ValueError(
            f"Invalid LR/HR dimensions: "
            f"{lr.shape}, {hr.shape}"
        )

    # Crop excess bottom/right pixels.
    # Never resize the HR ground-truth image.
    hr = hr[:target_h, :target_w]

    return lr, hr


def random_crop_pair(lr, hr, patch_size=40, scale=4):
    """
    Extract spatially corresponding LR and HR patches.

    For scale = 4:
    LR patch: 40 x 40
    HR patch: 160 x 160
    """

    lr, hr = align_pair(lr, hr, scale)

    height, width = lr.shape[:2]

    # Check that the LR image is large enough.
    if (
        patch_size <= 0
        or height < patch_size
        or width < patch_size
    ):
        raise ValueError(
            "Invalid patch size for LR image"
        )

    # Randomly select the top-left LR coordinates.
    y = random.randint(0, height - patch_size)
    x = random.randint(0, width - patch_size)

    # Extract the LR patch.
    lr_patch = lr[
        y:y + patch_size,
        x:x + patch_size
    ]

    # Extract the corresponding HR patch.
    hr_patch = hr[
        y * scale:(y + patch_size) * scale,
        x * scale:(x + patch_size) * scale
    ]

    return lr_patch, hr_patch


def image_to_tensor(image):
    """
    Convert a NumPy image into a PyTorch tensor.

    HWC -> CHW
    uint8 -> float32
    [0, 255] -> [0, 1]
    """

    # Change channel order.
    image = image.transpose(2, 0, 1).copy()

    # Convert to a floating-point PyTorch tensor.
    tensor = torch.from_numpy(image).float()

    # Normalize pixel intensities.
    tensor = tensor / 255.0

    return tensor
