
"""Verify the DIV2K dataset and DataLoader outputs."""

import argparse
from tqdm import tqdm

from src.datasets.preprocessing import (
    find_image_pairs,
    load_rgb,
    align_pair
)

from src.datasets.div2k import create_dataloaders


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root-dir",
        default="data/DIV2K"
    )

    args = parser.parse_args()

    # Expected official DIV2K image ID ranges.
    splits = [
        ("train", 1, 800),
        ("valid", 801, 900)
    ]

    for split, first, last in splits:

        print(f"\nChecking {split} dataset...")

        # Find all corresponding image pairs.
        pairs = find_image_pairs(
            args.root_dir,
            split
        )

        # Generate the expected image IDs.
        expected = [
            f"{i:04d}"
            for i in range(first, last + 1)
        ]

        actual = [
            hr_path.stem
            for _, hr_path in pairs
        ]

        # Verify that no image IDs are missing.
        if actual != expected:

            raise ValueError(
                f"Incorrect image IDs in {split}"
            )

        cropped = 0

        # Verify every LR-HR pair.
        for lr_path, hr_path in tqdm(pairs):

            lr = load_rgb(lr_path)
            hr = load_rgb(hr_path)

            _, aligned_hr = align_pair(lr, hr)

            # Count images that needed border cropping.
            if hr.shape != aligned_hr.shape:
                cropped += 1

            # Ensure the images support 40x40 LR patches.
            if min(lr.shape[:2]) < 40:

                raise ValueError(
                    f"Image too small: {lr_path}"
                )

        print(f"Valid pairs: {len(pairs)}")
        print(f"HR border crops: {cropped}")

    # Initialize the DataLoaders.
    train_loader, valid_loader = create_dataloaders(
        args.root_dir
    )

    print("\nDataLoader verification")

    print(
        "Training samples:",
        len(train_loader.dataset)
    )

    # Retrieve one training batch.
    lr, hr = next(iter(train_loader))

    print("LR training batch:", lr.shape)
    print("HR training batch:", hr.shape)

    # Check training dimensions.
    assert lr.shape == (16, 3, 40, 40)
    assert hr.shape == (16, 3, 160, 160)

    # Check normalized pixel ranges.
    for tensor in (lr, hr):

        assert 0 <= tensor.min()
        assert tensor.max() <= 1

    # Retrieve one full validation image pair.
    lr, hr = next(iter(valid_loader))

    print("LR validation batch:", lr.shape)
    print("HR validation batch:", hr.shape)

    # Verify x4 spatial dimensions.
    assert hr.shape[-2:] == (
        lr.shape[-2] * 4,
        lr.shape[-1] * 4
    )

    print("\nAll dataset checks passed.")


if __name__ == "__main__":
    main()
