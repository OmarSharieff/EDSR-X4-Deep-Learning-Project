# DIV2K Dataset Preparation

## Dataset Overview

The DIVerse 2K (DIV2K) dataset is used for training and evaluating the EDSR-baseline ×4 model.

The dataset consists of 800 training image pairs and 100 validation image pairs.

Official website:

https://data.vision.ee.ethz.ch/cvl/DIV2K/

## Required Dataset Archives

- DIV2K_train_HR.zip
- DIV2K_train_LR_bicubic_X4.zip
- DIV2K_valid_HR.zip
- DIV2K_valid_LR_bicubic_X4.zip

Only the ×4 bicubic-downsampled low-resolution images are used.

## Dataset Installation

Run the following command from the repository root:

`python -m scripts.download_dataset`

Alternatively, download and extract the archives manually.

Verify the downloaded dataset using:

`python -m scripts.verify_dataset`

Use the `--root-dir` argument if the dataset is stored outside the repository.

## Expected Directory Structure

- data/DIV2K/
  - DIV2K_train_HR/
  - DIV2K_train_LR_bicubic/X4/
  - DIV2K_valid_HR/
  - DIV2K_valid_LR_bicubic/X4/

## Data Preprocessing

| Parameter | Value |
|---|---|
| Upscaling factor | 4 |
| LR patch size | 40 × 40 |
| HR patch size | 160 × 160 |
| Patches per image | 20 |
| Image format | RGB |
| Tensor datatype | float32 |
| Pixel value range | 0–1 |

Training patches are extracted dynamically using corresponding LR and HR coordinates.

Random horizontal flips and rotations in multiples of 90 degrees are applied identically to both images.

Validation images are loaded at full resolution without random cropping or augmentation.

Small HR dimension remainders are cropped from the bottom and right boundaries under the assumption that the official pairs are top-left aligned.

RGB mean subtraction is handled by the model rather than the dataset.

## Dataset Storage

The dataset is excluded from GitHub using `.gitignore`.

For collaborative GPU training, the dataset may be stored in a shared Google Drive folder and accessed through Google Colab.

The dataset should not be committed to the repository.

## Testing

Run the automated dataset tests using:

`python -m pytest tests/test_dataset.py tests/test_augmentation.py -v`