"""Measure Bicubic and export separately labeled published references."""
from pathlib import Path
from src.baselines import bicubic_upscale
from src.baselines.a_plus import PUBLISHED_RESULT as A_PLUS
from src.baselines.srcnn import PUBLISHED_RESULT as SRCNN
from src.baselines.vdsr import PUBLISHED_RESULT as VDSR
from src.evaluation import evaluate
from src.evaluation.evaluator import write_csv
from scripts.evaluate import parser_for_evaluation, setup


def main():
    args = parser_for_evaluation().parse_args()
    config, loader, metrics = setup(args)
    output = Path(args.output_dir or 'results/evaluation/bicubic')
    print(evaluate(lambda lr: bicubic_upscale(lr, config['model']['scale']), loader, metrics,
                   'bicubic', output, args.device, args.limit, args.save_count))
    rows = [{'method': 'Bicubic', 'psnr': 26.66, 'ssim': 0.8521, 'lpips': ''}, A_PLUS, SRCNN, VDSR]
    for row in rows:
        row.update(source='Lim et al. 2017 Table 3', dataset='DIV2K validation x4',
                   protocol='Published; exact demo-code conventions not independently verified')
    write_csv(output / 'published_references.csv', rows)


if __name__ == '__main__':
    main()
