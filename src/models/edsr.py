
"""Single-scale EDSR baseline for normalized RGB images."""

import torch
from torch import nn

from .residual_block import ResidualBlock
from .upsampler import Upsampler


class EDSR(nn.Module):

    def __init__(
        self,
        scale=4,
        in_channels=3,
        out_channels=3,
        num_res_blocks=16,
        num_features=64,
        kernel_size=3,
        residual_scale=1.0,
        rgb_range=1.0
    ):
        super().__init__()

        # Check that the configuration is compatible
        # with our RGB data engineering pipeline.
        if (in_channels, out_channels, rgb_range) != (3, 3, 1.0):
            raise ValueError(
                "Expected RGB inputs and outputs in the 0-1 scale."
            )

        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(
                "Use a positive odd kernel size."
            )

        if num_res_blocks < 1 or num_features < 1:
            raise ValueError(
                "Block and feature counts must be positive."
            )

        padding = kernel_size // 2

        # ======================================
        # 1. RGB MEAN SUBTRACTION
        # ======================================

        # Fixed RGB mean values from DIV2K.
        self.register_buffer(
            "rgb_mean",
            torch.tensor(
                [0.4488, 0.4371, 0.4040]
            ).view(1, 3, 1, 1)
        )

        # ======================================
        # 2. HEAD: SHALLOW FEATURE EXTRACTION
        # ======================================

        self.head = nn.Conv2d(
            in_channels,
            num_features,
            kernel_size,
            padding=padding
        )

        # ======================================
        # 3. BODY: DEEP FEATURE EXTRACTION
        # ======================================

        blocks = []

        # Create 16 independent residual blocks.
        for _ in range(num_res_blocks):

            blocks.append(
                ResidualBlock(
                    num_features,
                    kernel_size,
                    residual_scale
                )
            )

        # Add a convolution after the residual blocks.
        blocks.append(
            nn.Conv2d(
                num_features,
                num_features,
                kernel_size,
                padding=padding
            )
        )

        self.body = nn.Sequential(*blocks)

        # ======================================
        # 4. UPSAMPLING
        # ======================================

        self.upsampler = Upsampler(
            num_features,
            kernel_size,
            scale
        )

        # ======================================
        # 5. TAIL: IMAGE RECONSTRUCTION
        # ======================================

        self.tail = nn.Conv2d(
            num_features,
            out_channels,
            kernel_size,
            padding=padding
        )

    def forward(self, x):

        # Step 1: Subtract the fixed RGB mean.
        x = x - self.rgb_mean

        # Step 2: Extract shallow features.
        features = self.head(x)

        # Step 3: Extract deep residual features.
        residual = self.body(features)

        # Step 4: Global skip connection.
        features = features + residual

        # Step 5: Increase spatial resolution by x4.
        features = self.upsampler(features)

        # Step 6: Reconstruct the RGB image.
        sr = self.tail(features)

        # Step 7: Restore the original RGB mean.
        return sr + self.rgb_mean


def build_model(config):
    """
    Build EDSR using the existing YAML configuration.
    """

    settings = config["model"].copy()

    # The model name is descriptive metadata,
    # not an argument required by EDSR.
    settings.pop("name", None)

    return EDSR(**settings)
