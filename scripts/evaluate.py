"""Run full-image EDSR evaluation with a trained checkpoint."""
import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.datasets import DIV2KValidationDataset
from src.models import build_model
from src.evaluation import ImageMetrics, evaluate


def parser_for_evaluation():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/edsr_x4.yaml")
    parser.add_argument("--root-dir", help="Override the dataset location")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--color", choices=["rgb", "y"], default="rgb")
    parser.add_argument("--border", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Smoke-test image count only")
    parser.add_argument("--skip-lpips", action="store_true", help="Debug only; not final evaluation")
    parser.add_argument("--save-count", type=int, default=3)
    parser.add_argument("--output-dir")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing files in a non-empty output directory")
    return parser



def validate_run_options(args, method="edsr"):
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive.")

    if args.border < 0:
        raise ValueError("--border cannot be negative.")

    if args.save_count < 0:
        raise ValueError("--save-count cannot be negative.")

    if (
        args.limit is not None
        or args.skip_lpips
        or args.border != 4
    ) and not args.output_dir:
        raise ValueError(
            "Debug or nonstandard evaluation runs must "
            "specify a separate --output-dir."
        )

    suffix = "_y" if args.color == "y" else ""

    output = Path(
        args.output_dir
        or f"results/evaluation/{method}{suffix}"
    )

    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"{output} is not empty. Choose another "
            "--output-dir or pass --overwrite."
        )

    return output



def setup(args):
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    dataset = DIV2KValidationDataset(
        args.root_dir or config["dataset"]["root_dir"],
        scale=config["model"]["scale"],
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    metrics = ImageMetrics(args.device, args.border, args.color, not args.skip_lpips)
    return config, loader, metrics


def main():
    args = parser_for_evaluation()
    args.add_argument("--checkpoint", required=True)
    args = args.parse_args()
    output = validate_run_options(args)
    config, loader, metrics = setup(args)
    model = build_model(config).to(args.device)
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    for key in ("model_state_dict", "model_state", "model", "state_dict"):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    model.load_state_dict(state)
    model.eval()
    print(evaluate(model, loader, metrics, "edsr", output,
                   args.device, args.limit, args.save_count))


if __name__ == "__main__":
    main()
