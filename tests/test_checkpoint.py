"""Checkpoint round-trip tests (CPU; no real DIV2K required)."""
import torch
import pytest
from src.training.checkpoint import save_checkpoint, restore_checkpoint


def test_checkpoint_roundtrip(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    # Perform one real update so Adam has momentum statistics to save.
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()
    path = tmp_path / 'latest_checkpoint.pth'
    weights = model.state_dict()
    save_checkpoint({'model_state_dict': weights,
                     'optimizer_state_dict': optimizer.state_dict(),
                     'scheduler_state_dict': scheduler.state_dict(),
                     'epoch': 1, 'best_psnr': 20.0, 'history': [{'epoch': 1}],
                     'best_model_state_dict': weights, 'signature': {'scale': 4}}, path)
    restored = torch.nn.Linear(2, 1)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.01)
    restored_scheduler = torch.optim.lr_scheduler.StepLR(restored_optimizer, 1, gamma=0.5)
    epoch, psnr, history, best = restore_checkpoint(
        path, restored, restored_optimizer, restored_scheduler, 'cpu', {'scale': 4})
    assert epoch == 1 and psnr == 20.0 and history == [{'epoch': 1}]
    assert restored_optimizer.param_groups[0]['lr'] == 0.005
    assert restored_scheduler.last_epoch == 1
    assert restored_optimizer.state_dict()['state']
    for key in weights:
        torch.testing.assert_close(restored.state_dict()[key], weights[key])
        torch.testing.assert_close(best[key], weights[key])
    with pytest.raises(ValueError, match='Resume settings differ'):
        restore_checkpoint(path, restored, restored_optimizer, restored_scheduler, 'cpu', {'scale': 2})
