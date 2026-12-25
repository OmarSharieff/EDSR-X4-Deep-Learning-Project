"""Train and resume on a tiny synthetic dataset, not the real DIV2K."""
import csv
import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from src.models import build_model
from src.training import build_loss, build_optimizer, build_scheduler, train_one_epoch
from scripts.train import run_training


def test_loss_optimizer_and_scheduler():
    config = yaml.safe_load(open('configs/edsr_x4.yaml', encoding='utf-8'))
    model = torch.nn.Conv2d(3, 3, 1)
    loss = build_loss(config)
    assert loss(torch.zeros(1), torch.ones(1)).item() == 1.0
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    assert isinstance(optimizer, torch.optim.Adam)
    for _ in range(50):
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]['lr'] == pytest.approx(0.00005)


def test_training_updates_weights():
    # A tiny model keeps the unit test fast. The real EDSR is tested separately.
    model = torch.nn.Conv2d(3, 3, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    lr = torch.ones(1, 3, 4, 4)
    hr = torch.zeros_like(lr)
    before = model.weight.detach().clone()
    value = train_one_epoch(model, [(lr, hr)], torch.nn.L1Loss(), optimizer, 'cpu')
    assert np.isfinite(value)
    assert not torch.equal(before, model.weight)


def make_dataset(root):
    # Repeated pixels are used only to create a synthetic aligned pair.
    lr = np.random.default_rng(42).integers(0, 256, (8, 9, 3), dtype=np.uint8)
    hr = lr.repeat(4, axis=0).repeat(4, axis=1)
    for split, image_id in [('train', '0001'), ('valid', '0801')]:
        lr_dir = root / f'DIV2K_{split}_LR_bicubic' / 'X4'
        hr_dir = root / f'DIV2K_{split}_HR'
        lr_dir.mkdir(parents=True)
        hr_dir.mkdir(parents=True)
        Image.fromarray(lr).save(lr_dir / f'{image_id}x4.png')
        Image.fromarray(hr).save(hr_dir / f'{image_id}.png')


def test_integration_and_resume(tmp_path):
    root = tmp_path / 'DIV2K'
    make_dataset(root)
    with open('configs/edsr_x4.yaml', encoding='utf-8') as file:
        config = yaml.safe_load(file)
    # Use a smaller EDSR only for this automated test.
    config['model'].update(num_features=4, num_res_blocks=1)
    config['dataset'].update(root_dir=str(root), lr_patch_size=6, patches_per_image=2)
    config['training'].update(epochs=1, batch_size=1)
    config['scheduler']['step_size'] = 1
    output = tmp_path / 'run'
    first = run_training(config, 'cpu', output)
    assert len(first) == 1
    latest = output / 'latest_checkpoint.pth'
    best = output / 'best_model.pth'
    assert latest.exists() and best.exists()
    model = build_model(config)
    model.load_state_dict(torch.load(best, weights_only=True))
    # Resume, even if the derived best weights and CSV need rebuilding.
    best.unlink()
    (output / 'training_history.csv').unlink()
    config['training']['epochs'] = 2
    second = run_training(config, 'cpu', output, resume=latest)
    assert [row['epoch'] for row in second] == [1, 2]
    assert second[1]['learning_rate'] == pytest.approx(0.00005)
    assert best.exists()
    with (output / 'training_history.csv').open() as file:
        assert len(list(csv.DictReader(file))) == 2
    # Compare against an uninterrupted two-epoch run on the same CPU.
    uninterrupted = tmp_path / 'uninterrupted'
    run_training(config, 'cpu', uninterrupted)
    resumed_state = torch.load(latest, weights_only=True)
    continuous_state = torch.load(uninterrupted / 'latest_checkpoint.pth', weights_only=True)
    for key, value in resumed_state['model_state_dict'].items():
        torch.testing.assert_close(value, continuous_state['model_state_dict'][key])
    assert resumed_state['history'] == continuous_state['history']
    with pytest.raises(FileExistsError):
        run_training(config, 'cpu', output)
