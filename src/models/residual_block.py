
"""Residual building block used by EDSR."""

from torch import nn


class ResidualBlock(nn.Module):

    def __init__(
        self,
        num_features=64,
        kernel_size=3,
        residual_scale=1.0
    ):
        super().__init__()

        padding = kernel_size // 2

        # First convolutional layer.
        self.conv1 = nn.Conv2d(
            num_features,
            num_features,
            kernel_size,
            padding=padding
        )

        # Introduce non-linearity.
        self.relu = nn.ReLU()

        # Second convolutional layer.
        self.conv2 = nn.Conv2d(
            num_features,
            num_features,
            kernel_size,
            padding=padding
        )

        # 1.0 means no residual scaling.
        self.residual_scale = residual_scale

    def forward(self, x):

        residual = self.conv1(x)

        residual = self.relu(residual)

        residual = self.conv2(residual)

        # Local skip connection.
        return x + self.residual_scale * residual
