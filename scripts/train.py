"""Train EDSR from scratch or resume a completed epoch."""
import argparse
from pathlib import Path
import torch
import yaml

from src.datasets import create_dataloaders
from src.models import build_model
from src.evaluation import ImageMetrics
from src.training import build_loss, build_optimizer, build_scheduler
from src.training import train_one_epoch, validate
from src.training.checkpoint import save_checkpoint, restore_checkpoint
from src.utils.reproducibility import set_seed
from src.utils.logger import write_history


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('Expected a positive integer.')
    return value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/edsr_x4.yaml')
    parser.add_argument('--root-dir', help='Override the DIV2K dataset path')
    parser.add_argument('--device', choices=['cpu', 'cuda'],
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=positive_int, help='Total target epochs, not additional epochs')
    parser.add_argument('--batch-size', type=positive_int)
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--save-dir', help='Checkpoint and history directory')
    parser.add_argument('--resume', help='Path to latest_checkpoint.pth in the same save directory')
    parser.add_argument('--max-train-batches', type=positive_int, help='Smoke tests only')
    parser.add_argument('--max-valid-images', type=positive_int, help='Smoke tests only')
    return parser.parse_args()


def run_training(config, device, save_dir, resume=None,
                 max_train_batches=None, max_valid_images=None):
    """Connect the completed dataset, model, loss, optimizer and metrics."""
    training = config['training']
    dataset = config['dataset']
    save_dir = Path(save_dir)
    latest = save_dir / 'latest_checkpoint.pth'
    best = save_dir / 'best_model.pth'
    history_path = save_dir / 'training_history.csv'
    if resume:
        if Path(resume).resolve() != latest.resolve():
            raise ValueError('Resume from latest_checkpoint.pth in the same save directory.')
    elif latest.exists() or best.exists() or history_path.exists():
        raise FileExistsError('This directory contains a run. Resume it or choose a new --save-dir.')
    if training['epochs'] < 1 or training['batch_size'] < 1 or dataset['num_workers'] < 0:
        raise ValueError('Invalid epoch, batch size or worker count.')
    if not config['checkpoint'].get('save_every_epoch', True):
        raise ValueError('This pipeline saves checkpoints after every epoch.')
    if str(device) == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Select a GPU runtime or use --device cpu.')

    # Settings that must stay the same when resuming an existing run.
    # Epoch target, device and storage paths can change for a team handover.
    signature = {
        'model': config['model'].copy(),
        'dataset': {k: v for k, v in dataset.items() if k not in ('root_dir', 'num_workers')},
        'training': {k: v for k, v in training.items() if k != 'epochs'},
        'scheduler': config['scheduler'].copy(),
        'max_train_batches': max_train_batches,
        'max_valid_images': max_valid_images,
        'validation_protocol': 'rgb-8bit-border4-no-lpips',
    }

    set_seed(training['seed'])
    train_loader, valid_loader = create_dataloaders(
        root_dir=dataset['root_dir'], batch_size=training['batch_size'],
        patch_size=dataset['lr_patch_size'], patches_per_image=dataset['patches_per_image'],
        scale=config['model']['scale'], augmentation=dataset['augmentation'],
        num_workers=dataset['num_workers'])
    # Check that a resumed run uses the same image IDs (not just the same count).
    signature['train_ids'] = [hr.stem for _, hr in train_loader.dataset.pairs]
    signature['valid_ids'] = list(valid_loader.dataset.image_ids)
    model = build_model(config).to(device)
    criterion = build_loss(config)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    # During training, PSNR selects the best checkpoint. LPIPS is reserved
    # for the final evaluation, so no additional network is needed here.
    metrics = ImageMetrics(device=device, border=4, color='rgb', use_lpips=False)
    completed_epoch, best_psnr, history, best_weights = 0, float('-inf'), [], None

    if resume:
        completed_epoch, best_psnr, history, best_weights = restore_checkpoint(
            resume, model, optimizer, scheduler, device, signature)
        # Rebuild these derived files from the last complete checkpoint.
        save_checkpoint(best_weights, best)
        if history:
            write_history(history_path, history)
    if completed_epoch >= training['epochs']:
        print(f'Already completed {completed_epoch} epochs. Increase --epochs to continue.')
        return history

    print(f'Device: {device} | Train samples: {len(train_loader.dataset)} | '
          f'Validation images: {len(valid_loader.dataset)}')
    print(f'Checkpoints: {save_dir.resolve()}')
    if max_train_batches is not None or max_valid_images is not None:
        print('SMOKE TEST ONLY: limited batches/images; not final experimental results.')

    for epoch in range(completed_epoch + 1, training['epochs'] + 1):
        # Derive the random seed from the epoch number so a resumed epoch
        # uses the same sampling scheme as an uninterrupted run.
        set_seed(training['seed'] + epoch)
        learning_rate = optimizer.param_groups[0]['lr']
        print(f'\nEpoch {epoch}/{training["epochs"]} | LR: {learning_rate:.6g}')
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer,
                                     device, max_train_batches)
        psnr, ssim = validate(model, valid_loader, metrics, device, max_valid_images)
        # Step after validation and save the scheduler for the next epoch.
        scheduler.step()
        history.append({'epoch': epoch, 'train_l1': train_loss,
                        'val_psnr': psnr, 'val_ssim': ssim, 'learning_rate': learning_rate})
        improved = psnr > best_psnr
        if improved:
            best_psnr = psnr
            # Copy weights so later optimizer steps cannot change the best model.
            best_weights = {key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()}
        # Latest checkpoint includes the complete state required to resume.
        save_checkpoint({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_psnr': best_psnr,
            'best_model_state_dict': best_weights,
            'history': history,
            'signature': signature,
            'config': config,
        }, latest)
        # Save inference-only best weights after the resumable checkpoint.
        if improved:
            save_checkpoint(best_weights, best)
        write_history(history_path, history)
        print(f'L1: {train_loss:.6f} | PSNR: {psnr:.3f} dB | SSIM: {ssim:.5f}'
              + (' | New best model saved' if improved else ''))
    return history


def main():
    args = parse_args()
    with open(args.config, encoding='utf-8') as file:
        config = yaml.safe_load(file)
    if args.root_dir is not None:
        config['dataset']['root_dir'] = args.root_dir
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
    if args.num_workers is not None:
        config['dataset']['num_workers'] = args.num_workers
    save_dir = args.save_dir or config['checkpoint']['save_dir']
    # Never accidentally save a smoke-test model as the main experiment.
    if (args.max_train_batches is not None or args.max_valid_images is not None) and not args.save_dir:
        raise ValueError('For limited smoke tests, specify a separate --save-dir, e.g. checkpoints/smoke.')
    if (args.max_train_batches is not None or args.max_valid_images is not None) and Path(save_dir).resolve() == Path(config['checkpoint']['save_dir']).resolve():
        raise ValueError('Smoke tests must not use the main checkpoint directory.')
    run_training(config, args.device, save_dir, args.resume,
                 args.max_train_batches, args.max_valid_images)


if __name__ == '__main__':
    main()
