'''
This is very important for Data Engineering as it combines our preprocessing and augmentation functions into PyTorch-compatible datasets.
'''


"""PyTorch datasets and DataLoaders for DIV2K."""

from torch.utils.data import Dataset, DataLoader

from .preprocessing import (
    find_image_pairs,
    load_rgb,
    align_pair,
    random_crop_pair,
    image_to_tensor
)

from .augmentation import augment_pair


class DIV2KTrainDataset(Dataset):
    """
    DIV2K training dataset.

    Returns randomly extracted LR-HR patch pairs.
    """

    def __init__(
        self,
        root_dir,
        patch_size=40,
        patches_per_image=20,
        scale=4,
        augmentation=True
    ):

        # Find all training image pairs.
        self.pairs = find_image_pairs(
            root_dir,
            "train",
            scale
        )

        # Validate the patch settings.
        if patch_size <= 0 or patches_per_image <= 0:
            raise ValueError(
                "Patch size and patches per image "
                "must be positive"
            )

        # Store dataset settings.
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.scale = scale
        self.augmentation = augmentation

    def __len__(self):
        """
        Return the number of training samples
        in one epoch.
        """

        return len(self.pairs) * self.patches_per_image #we obtain 20 patches for every image

    def __getitem__(self, index):
        """
        Load one random LR-HR training patch pair.
        """

        # Each image is sampled 20 times per epoch.
        image_index = index // self.patches_per_image

        # Retrieve the corresponding image paths.
        lr_path, hr_path = self.pairs[image_index]

        # Load the full images.
        lr = load_rgb(lr_path)
        hr = load_rgb(hr_path)

        # Extract corresponding random patches.
        lr, hr = random_crop_pair(
            lr,
            hr,
            self.patch_size,
            self.scale
        )

        # Apply paired data augmentation if enabled.
        if self.augmentation:
            lr, hr = augment_pair(lr, hr)

        # Convert both patches to PyTorch tensors.
        lr = image_to_tensor(lr)
        hr = image_to_tensor(hr)

        return lr, hr


class DIV2KValidationDataset(Dataset):
    """
    DIV2K validation dataset.

    Returns full LR-HR image pairs without
    random cropping or augmentation.
    """

    def __init__(self, root_dir, scale=4):

        # Find all validation image pairs.
        self.pairs = find_image_pairs(
            root_dir,
            "valid",
            scale
        )

        self.scale = scale

        # Store image IDs for evaluation and saving results.
        self.image_ids = [
            hr_path.stem for _, hr_path in self.pairs
        ]

    def __len__(self):

        return len(self.pairs)

    def __getitem__(self, index):

        # Retrieve the image paths.
        lr_path, hr_path = self.pairs[index]

        # Load both complete images.
        lr = load_rgb(lr_path)
        hr = load_rgb(hr_path)

        # Ensure correct x4 dimensions.
        lr, hr = align_pair(lr, hr, self.scale)

        # Convert images to PyTorch tensors.
        lr = image_to_tensor(lr)
        hr = image_to_tensor(hr)

        return lr, hr


def create_dataloaders(
    root_dir,
    batch_size=16,
    patch_size=40,
    patches_per_image=20,
    scale=4,
    augmentation=True,
    num_workers=0
):
    """
    Create the training and validation DataLoaders.
    """

    # Initialize the training dataset.
    train_dataset = DIV2KTrainDataset(
        root_dir=root_dir,
        patch_size=patch_size,
        patches_per_image=patches_per_image,
        scale=scale,
        augmentation=augmentation
    )

    # Initialize the validation dataset.
    valid_dataset = DIV2KValidationDataset(
        root_dir=root_dir,
        scale=scale
    )

    # Training DataLoader.
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    # Validation images have different dimensions.
    # Therefore, we use a batch size of one.
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, valid_loader
