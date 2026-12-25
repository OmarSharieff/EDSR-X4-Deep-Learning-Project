"""Reconstruction loss used in the original EDSR paper."""
from torch import nn


def build_loss(config):
    # L1 measures the average absolute pixel error between SR and HR.
    if config['training']['loss'].lower() != 'l1':
        raise ValueError('This training pipeline supports L1 loss only.')
    return nn.L1Loss()
