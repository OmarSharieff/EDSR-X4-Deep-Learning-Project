"""Run full-image EDSR evaluation with a trained checkpoint."""
import argparse
import torch
import yaml
from torch.utils.data import DataLoader
from src.datasets import DIV2KValidationDataset
from src.models import build_model
from src.evaluation import ImageMetrics, evaluate


def parser_for_evaluation():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/edsr_x4.yaml')
    parser.add_argument('--root-dir', help='Override the dataset location')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--color', choices=['rgb', 'y'], default='rgb')
    parser.add_argument('--border', type=int, default=4)
    parser.add_argument('--limit', type=int, help='Smoke-test image count only')
    parser.add_argument('--skip-lpips', action='store_true', help='Debug only; not final evaluation')
    parser.add_argument('--save-count', type=int, default=3)
    parser.add_argument('--output-dir')
    return parser


def setup(args):
    with open(args.config, encoding='utf-8') as file:
        config = yaml.safe_load(file)
    dataset = DIV2KValidationDataset(args.root_dir or config['dataset']['root_dir'],
                                     scale=config['model']['scale'])
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    metrics = ImageMetrics(args.device, args.border, args.color, not args.skip_lpips)
    return config, loader, metrics


def main():
    parser = parser_for_evaluation()
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    config, loader, metrics = setup(args)
    model = build_model(config).to(args.device)
    # Support plain state_dict and common future training-checkpoint formats.
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    for key in ('model_state_dict', 'model_state', 'model', 'state_dict'):
        if key in state:
            state = state[key]
            break
    model.load_state_dict(state)
    model.eval()
    print(evaluate(model, loader, metrics, 'edsr', args.output_dir or 'results/evaluation/edsr',
                   args.device, args.limit, args.save_count))


if __name__ == '__main__':
    main()
