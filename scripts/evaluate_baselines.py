"""Measure Bicubic and export separately labeled literature references."""
import argparse
from pathlib import Path

from src.baselines import bicubic_upscale
from src.baselines.a_plus import PUBLISHED_RESULT as A_PLUS
from src.baselines.srcnn import PUBLISHED_RESULT as SRCNN
from src.baselines.vdsr import PUBLISHED_RESULT as VDSR
from src.evaluation import evaluate
from src.evaluation.evaluator import write_csv
from scripts.evaluate import parser_for_evaluation, setup, validate_run_options


def main():
    args = parser_for_evaluation().parse_args()
    output = validate_run_options(args)
    config, loader, metrics = setup(args)
    print(evaluate(
        lambda lr: bicubic_upscale(lr, config["model"]["scale"]),
        loader, metrics, "bicubic", output, args.device, args.limit, args.save_count,
    ))
    # Literature values are not locally measured results. Keep them outside
    # the local evaluation directory and label their protocol limitations.
    refs = [
        {"method": "Bicubic", "psnr": 26.66, "ssim": 0.8521, "lpips": "",
         "source": "Lim et al. (2017), Table 3"},
        A_PLUS, SRCNN, VDSR,
    ]
    for row in refs:
        row.update(
            source=row.get("source") or "Lim et al. (2017), Table 3",
            dataset="DIV2K validation, ×4 (as reported)",
            protocol="Published result; exact metric implementation and demo-code conventions not independently reproduced",
        )
    write_csv("results/literature/lim_2017_table3.csv", refs)


if __name__ == "__main__":
    main()
