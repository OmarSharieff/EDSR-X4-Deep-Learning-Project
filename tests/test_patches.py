import pytest
import torch
from src.models import EDSR
from scripts.make_patches import compare_patch


class SmallDataset:
    """One random image pair with the same interface as the validation dataset."""
    scale = 4
    image_ids = ['0801']

    def __getitem__(self, index):
        return torch.rand(3, 16, 20), torch.rand(3, 64, 80)


def test_patch_is_saved(tmp_path):
    model = EDSR(num_res_blocks=1, num_features=8).eval()
    path = compare_patch(model, SmallDataset(), '0801', 10, 5, 32, tmp_path)
    assert path.name == '0801_x10_y5.png'
    assert path.exists()


def test_patch_outside_image(tmp_path):
    model = EDSR(num_res_blocks=1, num_features=8).eval()
    with pytest.raises(ValueError):
        compare_patch(model, SmallDataset(), '0801', 60, 5, 32, tmp_path)


def test_unknown_image(tmp_path):
    with pytest.raises(ValueError):
        compare_patch(None, SmallDataset(), '9999', 0, 0, 32, tmp_path)
