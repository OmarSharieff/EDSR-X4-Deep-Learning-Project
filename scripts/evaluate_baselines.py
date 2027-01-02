
"""Evaluate Bicubic interpolation on DIV2K validation images."""

from src.baselines import bicubic_upscale
from src.evaluation import evaluate

from scripts.evaluate import (
    parser_for_evaluation,
    setup,
    validate_run_options,
)


def main():
    args = parser_for_evaluation().parse_args()

    output = validate_run_options(args, method="bicubic")
    config, loader, metrics = setup(args)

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
