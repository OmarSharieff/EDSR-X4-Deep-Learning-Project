"""Combine measured summaries without silently mixing evaluation protocols."""
import argparse
import csv
from pathlib import Path
from src.evaluation.evaluator import write_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bicubic', default='results/evaluation/bicubic/summary.csv')
    parser.add_argument('--edsr', default='results/evaluation/edsr/summary.csv')
    parser.add_argument('--output', default='results/metrics/comparison_results.csv')
    args = parser.parse_args()
    rows = []
    for path in (args.bicubic, args.edsr):
        with open(path, newline='', encoding='utf-8') as file:
            rows.append(next(csv.DictReader(file)))
    for key in ('n_images', 'color', 'border', 'quantization', 'lpips_net'):
        if rows[0][key] != rows[1][key]:
            raise ValueError(f'Inconsistent evaluation setting: {key}')
    # The per-image CSVs also identify which images were actually evaluated.
    ids = []
    for path in (args.bicubic, args.edsr):
        with (Path(path).parent / 'per_image.csv').open(newline='', encoding='utf-8') as file:
            ids.append([row['image_id'] for row in csv.DictReader(file)])
    if ids[0] != ids[1]:
        raise ValueError('Different validation image IDs.')
    write_csv(args.output, rows)
    print(f'Saved {args.output}. Qualitative figures are generated during evaluation.')


if __name__ == '__main__':
    main()
