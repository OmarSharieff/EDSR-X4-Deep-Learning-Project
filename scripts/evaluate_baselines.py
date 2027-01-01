
"""Evaluate Bicubic interpolation on DIV2K validation images."""

from src.baselines import bicubic_upscale
from src.evaluation import evaluate

from scripts.evaluate import (
    parser_for_evaluation,
    setup,
    validate_run_options,
)


def main():

    # Read evaluation settings.
    args = parser_for_evaluation().parse_args()

    # Set the default Bicubic output directory.
    if args.output_dir is None:
        if args.limit is None and not args.skip_lpips:
            args.output_dir = (
                "results/evaluation/bicubic_y"
                if args.color == "y"
                else "results/evaluation/bicubic"
            )

    # Validate settings and prepare the dataset and metrics.
    output = validate_run_options(args)
    config, loader, metrics = setup(args)

    # Evaluate Bicubic interpolation.
    summary = evaluate(
        lambda lr: bicubic_upscale(
            lr, config["model"]["scale"]
        ),
        loader,
        metrics,
        "bicubic",
        output,
        args.device,
        args.limit,
        args.save_count,
    )

    print(summary)


if __name__ == "__main__":
    main()
