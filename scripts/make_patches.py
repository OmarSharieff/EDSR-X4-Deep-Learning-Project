"""Save zoomed comparisons of chosen regions for the report."""
import argparse
from pathlib import Path
import torch
import yaml
from torch.nn import functional as F
from src.baselines import bicubic_upscale
from src.datasets import DIV2KValidationDataset
from src.evaluation.visualization import save_comparison
from src.models import build_model


# Regions chosen by hand: (image ID, left x, top y) in HR pixels.
# evaluate.py always zooms on the image center, which is not always interesting.
PATCHES = [
    ('0821', 380, 180),   # clean lines, one of the largest PSNR gains
    ('0896', 420, 360),   # feathers against a plain sky
    ('0829', 1180, 700),  # butterfly wing, one of the smallest gains
    ('0866', 1060, 1080),  # grass and stones, the smallest gain
]


def compare_patch(model, dataset, image_id, x, y, size, output_dir, device='cpu'):
    if image_id not in dataset.image_ids:
        raise ValueError(f'Unknown validation image ID: {image_id}')
    lr, hr = dataset[dataset.image_ids.index(image_id)]
    lr, hr = lr.unsqueeze(0).to(device), hr.unsqueeze(0).to(device)
    with torch.inference_mode():
        sr = model(lr).clamp(0, 1)
    images = {
        # Nearest neighbor only repeats the pixels, so we see the real input.
        'LR input': F.interpolate(lr, scale_factor=dataset.scale, mode='nearest'),
        'Bicubic': bicubic_upscale(lr, dataset.scale),
        'EDSR': sr,
        'Ground truth': hr,
    }
    path = Path(output_dir) / f'{image_id}_x{x}_y{y}.png'
    save_comparison(images, path, patch_size=size, xy=(x, y))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/edsr_x4.yaml')
    parser.add_argument('--checkpoint', default='checkpoints/best_model.pth')
    parser.add_argument('--root-dir', help='Override the dataset location')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--image-id', help='One image instead of the default list, e.g. 0821')
    parser.add_argument('--x', type=int, default=0, help='Left edge of the patch in HR pixels')
    parser.add_argument('--y', type=int, default=0, help='Top edge of the patch in HR pixels')
    parser.add_argument('--size', type=int, default=128, help='Patch size in HR pixels')
    parser.add_argument('--output-dir', default='results/figures/patches')
    args = parser.parse_args()

    with open(args.config, encoding='utf-8') as file:
        config = yaml.safe_load(file)
    dataset = DIV2KValidationDataset(args.root_dir or config['dataset']['root_dir'],
                                     scale=config['model']['scale'])
    model = build_model(config).to(args.device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=args.device, weights_only=True))
    model.eval()

    patches = [(args.image_id, args.x, args.y)] if args.image_id else PATCHES
    for image_id, x, y in patches:
        path = compare_patch(model, dataset, image_id, x, y, args.size, args.output_dir, args.device)
        print(f'Saved {path}')


if __name__ == '__main__':
    main()
