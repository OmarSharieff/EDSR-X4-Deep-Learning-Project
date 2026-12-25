"""Save and restore model, optimizer and scheduler at epoch boundaries."""
from pathlib import Path
import torch


def save_checkpoint(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write a temporary file before replacing a previous checkpoint.
    # This reduces the risk of losing a good file during interruption.
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def restore_checkpoint(path, model, optimizer, scheduler, device, signature):
    # The checkpoint contains tensors and basic Python data only.
    state = torch.load(path, map_location=device, weights_only=True)
    if state['signature'] != signature:
        raise ValueError('Resume settings differ. Use the same model, training '
                         'settings and smoke-test limits as the original run.')
    model.load_state_dict(state['model_state_dict'])
    optimizer.load_state_dict(state['optimizer_state_dict'])
    scheduler.load_state_dict(state['scheduler_state_dict'])
    return (state['epoch'], state['best_psnr'], state['history'],
            state['best_model_state_dict'])
