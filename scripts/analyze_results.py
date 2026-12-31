"""Compare EDSR with Bicubic image by image."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.evaluator import write_csv

METRICS = ("psnr", "ssim", "lpips")
PROTOCOL_FIELDS = ("n_images", "color", "border", "quantization", "lpips_net")


def read_csv(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _unique_by_id(rows, label):
    result = {}
    for row in rows:
        image_id = row.get("image_id", "").strip()
        if not image_id:
            raise ValueError(f"{label}: missing image_id.")
        if image_id in result:
            raise ValueError(f"{label}: duplicate image_id {image_id}.")
        missing = [key for key in METRICS if key not in row]
        if missing:
            raise ValueError(f"{label}: missing metric columns {missing}.")
        result[image_id] = row
    if not result:
        raise ValueError(f"{label}: no image rows.")
    return result


def check_protocol(bicubic_dir, edsr_dir):
    bicubic_rows = read_csv(Path(bicubic_dir) / "summary.csv")
    edsr_rows = read_csv(Path(edsr_dir) / "summary.csv")
    if len(bicubic_rows) != 1 or len(edsr_rows) != 1:
        raise ValueError("Each evaluation summary must contain exactly one row.")
    bicubic, edsr = bicubic_rows[0], edsr_rows[0]
    for key in PROTOCOL_FIELDS:
        if key not in bicubic or key not in edsr:
            raise ValueError(f"Missing protocol field: {key}")
        if bicubic[key] != edsr[key]:
            raise ValueError(f"Inconsistent evaluation setting: {key}")
    if bicubic.get("method") != "bicubic" or edsr.get("method") != "edsr":
        raise ValueError("Expected summary methods 'bicubic' and 'edsr'.")
    if bicubic["lpips_net"] == "disabled":
        # Both disabled is valid for debugging, but the result must not be
        # represented as a complete three-metric comparison.
        pass
    return bicubic, edsr


def compare_images(bicubic_rows, edsr_rows):
    bicubic = _unique_by_id(bicubic_rows, "Bicubic")
    edsr = _unique_by_id(edsr_rows, "EDSR")
    if bicubic.keys() != edsr.keys():
        raise ValueError("Different validation image IDs.")
    rows = []
    for image_id in sorted(bicubic):
        row = {"image_id": image_id}
        for key in METRICS:
            old_text, new_text = bicubic[image_id][key], edsr[image_id][key]
            if old_text in ("", None) or new_text in ("", None):
                row[f"bicubic_{key}"] = ""
                row[f"edsr_{key}"] = ""
                row[f"{key}_gain"] = ""
                continue
            old, new = float(old_text), float(new_text)
            if not math.isfinite(old) or not math.isfinite(new):
                raise ValueError(f"Non-finite {key} value for image {image_id}.")
            row[f"bicubic_{key}"] = old
            row[f"edsr_{key}"] = new
            row[f"{key}_gain"] = old - new if key == "lpips" else new - old
        rows.append(row)
    return sorted(rows, key=lambda row: row["psnr_gain"], reverse=True)


def summarize(rows):
    summary = []
    for key in METRICS:
        gains = [float(row[f"{key}_gain"]) for row in rows
                 if row[f"{key}_gain"] not in ("", None)]
        if gains:
            summary.append({
                "metric": key, "n_images": len(gains),
                "mean_gain": mean(gains), "min_gain": min(gains),
                "max_gain": max(gains),
                "images_won": sum(gain > 0 for gain in gains),
            })
    return summary


def save_gain_chart(rows, path):
    gains = [float(row["psnr_gain"]) for row in rows]
    if not gains:
        raise ValueError("No PSNR gains to plot.")
    average = mean(gains)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(1, len(gains) + 1), gains, width=0.7)
    ax.axhline(average, color="black", linestyle="--", linewidth=1,
               label=f"Average gain: {average:.2f} dB")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Validation images, sorted by gain")
    ax.set_ylabel("PSNR gain over Bicubic (dB)")
    ax.set_title("EDSR improvement for each image")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bicubic-dir", default="results/evaluation/bicubic")
    parser.add_argument("--edsr-dir", default="results/evaluation/edsr")
    parser.add_argument("--output-dir", default="results/analysis")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    if args.top < 1:
        raise ValueError("top must be positive")
    check_protocol(args.bicubic_dir, args.edsr_dir)
    rows = compare_images(
        read_csv(Path(args.bicubic_dir) / "per_image.csv"),
        read_csv(Path(args.edsr_dir) / "per_image.csv"),
    )
    summary = summarize(rows)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_image_gains.csv", rows)
    write_csv(output / "gain_summary.csv", summary)
    save_gain_chart(rows, output / "psnr_gain.png")
    for item in summary:
        print(f"{item['metric'].upper()}: mean gain {item['mean_gain']:+.4f} | "
              f"EDSR better on {item['images_won']}/{item['n_images']} images")


if __name__ == "__main__":
    main()
