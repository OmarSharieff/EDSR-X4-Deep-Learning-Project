'''
This script automatically downloads the four required ZIP archives from the official DIV2K website and extracts them into the correct directories.
'''
"""Download and extract the required DIV2K dataset."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import requests
from tqdm import tqdm


# Official DIV2K website.
BASE_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"


# Each entry contains:
# (ZIP filename, destination folder, expected image count)

ARCHIVES = [
    (
        "DIV2K_train_HR.zip",
        "DIV2K_train_HR",
        800
    ),
    (
        "DIV2K_train_LR_bicubic_X4.zip",
        "DIV2K_train_LR_bicubic/X4",
        800
    ),
    (
        "DIV2K_valid_HR.zip",
        "DIV2K_valid_HR",
        100
    ),
    (
        "DIV2K_valid_LR_bicubic_X4.zip",
        "DIV2K_valid_LR_bicubic/X4",
        100
    )
]


def download(url, path):
    """
    Download a file with a progress bar.
    """

    # Use a temporary file until downloading is complete.
    temporary = path.with_suffix(".part")

    with requests.get(
        url,
        stream=True,
        timeout=(15, 120)
    ) as response:

        response.raise_for_status()

        total = int(
            response.headers.get("Content-Length", 0)
        )

        with temporary.open("wb") as file:

            with tqdm(
                total=total or None,
                unit="B",
                unit_scale=True,
                desc=path.name
            ) as progress:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):

                    file.write(chunk)
                    progress.update(len(chunk))

    # Rename only after the download finishes.
    temporary.replace(path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root-dir",
        default="data/DIV2K"
    )

    args = parser.parse_args()

    root = Path(args.root_dir)

    root.mkdir(
        parents=True,
        exist_ok=True
    )

    # Download and extract each required archive.
    for name, folder, count in ARCHIVES:

        destination = root / folder

        # Skip folders that appear to be complete.
        existing_images = list(destination.glob("*.png"))

        if len(existing_images) == count:

            print(f"Already present: {folder}")
            continue

        archive = root / name

        # Download the ZIP if it does not exist.
        if not archive.exists():

            download(
                BASE_URL + name,
                archive
            )

        destination.mkdir(
            parents=True,
            exist_ok=True
        )

        print(f"Extracting {name}...")

        with ZipFile(archive) as zip_file:

            # Select only valid PNG entries.
            members = [
                member
                for member in zip_file.namelist()
                if Path(member).suffix.lower() == ".png"
                and "__MACOSX" not in member
                and not Path(member).name.startswith(".")
            ]

            names = [
                Path(member).name for member in members
            ]

            # Verify image count and filename uniqueness.
            if (
                len(members) != count
                or len(set(names)) != count
            ):
                raise ValueError(
                    f"Unexpected PNG count in {name}"
                )

            # Extract images into the expected folder.
            for member in tqdm(
                members,
                desc=f"Extracting {name}"
            ):

                output_path = (
                    destination / Path(member).name
                )

                with zip_file.open(member) as source:

                    output_path.write_bytes(
                        source.read()
                    )

        print(
            f"Extracted {count} images "
            f"to {destination}"
        )

    print("Dataset download completed.")
    print("Run scripts.verify_dataset next.")


if __name__ == "__main__":
    main()
