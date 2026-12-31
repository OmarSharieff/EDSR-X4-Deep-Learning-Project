"""Compare EDSR with Bicubic image by image."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.evaluation.evaluator import write_csv


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def check_protocol(bicubic_dir, edsr_dir):
    # Both runs must use the same settings, otherwise the gains mean nothing.
    bicubic = read_csv(Path(bicubic_dir) / 'summary.csv')[0]
    edsr = read_csv(Path(edsr_dir) / 'summary.csv')[0]
    for key in ('n_images', 'color', 'border', 'quantization', 'lpips_net'):
        if bicubic[key] != edsr[key]:
            raise ValueError(f'Inconsistent evaluation setting: {key}')


def compare_images(bicubic_rows, edsr_rows):
    """Return one row per image, sorted from the largest to the smallest PSNR gain."""
    bicubic = {row['image_id']: row for row in bicubic_rows}
    edsr = {row['image_id']: row for row in edsr_rows}
    if not bicubic or bicubic.keys() != edsr.keys():
        raise ValueError('Different validation image IDs.')
    rows = []
    for image_id in bicubic:
        row = {'image_id': image_id}
        for key in ('psnr', 'ssim', 'lpips'):
            # LPIPS is empty when the evaluation used --skip-lpips.
            if not bicubic[image_id][key] or not edsr[image_id][key]:
                row[f'{key}_gain'] = ''
                continue
            old, new = float(bicubic[image_id][key]), float(edsr[image_id][key])
            row[f'bicubic_{key}'] = old
            row[f'edsr_{key}'] = new
            # Lower LPIPS is better, so we reverse the sign.
            # A positive gain always means that EDSR is better.
            row[f'{key}_gain'] = old - new if key == 'lpips' else new - old
        rows.append(row)
    return sorted(rows, key=lambda row: row['psnr_gain'], reverse=True)


def summarize(rows):
    """Average gain and number of images where EDSR is better, for each metric."""
    summary = []
    for key in ('psnr', 'ssim', 'lpips'):
        gains = [row[f'{key}_gain'] for row in rows if row[f'{key}_gain'] != '']
        if gains:
            summary.append({'metric': key, 'n_images': len(gains), 'mean_gain': mean(gains),
                            'min_gain': min(gains), 'max_gain': max(gains),
                            'images_won': sum(gain > 0 for gain in gains)})
    return summary


def save_gain_chart(rows, path):
    gains = [row['psnr_gain'] for row in rows]
    average = mean(gains)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(1, len(gains) + 1), gains, color='#2a78d6', width=0.7)
    ax.axhline(average, color='black', linestyle='--', linewidth=1,
               label=f'Average gain: {average:.2f} dB')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Validation images, sorted by gain')
    ax.set_ylabel('PSNR gain over Bicubic (dB)')
    ax.set_title('EDSR improvement for each image')
    ax.grid(axis='y', alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def print_rows(title, rows):
    print(f'\n{title}')
    for row in rows:
        print(f"  {row['image_id']}: {row['psnr_gain']:+.2f} dB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bicubic-dir', default='results/evaluation/bicubic')
    parser.add_argument('--edsr-dir', default='results/evaluation/edsr')
    parser.add_argument('--output-dir', default='results/analysis')
    parser.add_argument('--top', type=int, default=5, help='Number of best and worst images to print')
    args = parser.parse_args()
    if args.top < 1:
        raise ValueError('top must be positive')
    check_protocol(args.bicubic_dir, args.edsr_dir)
    rows = compare_images(read_csv(Path(args.bicubic_dir) / 'per_image.csv'),
                          read_csv(Path(args.edsr_dir) / 'per_image.csv'))
    summary = summarize(rows)
    output = Path(args.output_dir)
    write_csv(output / 'per_image_gains.csv', rows)
    write_csv(output / 'gain_summary.csv', summary)
    save_gain_chart(rows, output / 'psnr_gain.png')

    for item in summary:
        print(f"{item['metric'].upper()}: mean gain {item['mean_gain']:+.4f} | "
              f"EDSR better on {item['images_won']}/{item['n_images']} images")
    print_rows('Largest PSNR gains:', rows[:args.top])
    print_rows('Smallest PSNR gains:', rows[-args.top:][::-1])
    # Interesting cases for the discussion: more accurate pixels, but not a closer look.
    disagree = [row['image_id'] for row in rows
                if row['lpips_gain'] != '' and row['psnr_gain'] > 0 and row['lpips_gain'] < 0]
    print(f'\nBetter PSNR but worse LPIPS: {", ".join(disagree) if disagree else "none"}')
    print(f'Saved results to {output}')


if __name__ == '__main__':
    main()
