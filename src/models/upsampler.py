
"""Learnable x4 upsampling using two x2 Pixel Shuffle stages."""

from torch import nn


class Upsampler(nn.Module):

    def __init__(
        self,
        num_features=64,
        kernel_size=3,
        scale=4
    ):
        super().__init__()

        # Our project only supports x4 upscaling.
        if scale != 4:
            raise ValueError(
                "This project supports only x4 upscaling."
            )

        padding = kernel_size // 2

        self.layers = nn.Sequential(

            # Stage 1: Increase resolution by x2.
            nn.Conv2d(
                num_features,
                num_features * 4,
                kernel_size,
                padding=padding
            ),

            nn.PixelShuffle(2),

            # Stage 2: Increase resolution by another x2.
            nn.Conv2d(
                num_features,
                num_features * 4,
                kernel_size,
                padding=padding
            ),

            nn.PixelShuffle(2)
        )

    def forward(self, x):

        return self.layers(x)
