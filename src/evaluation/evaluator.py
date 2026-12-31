"""Evaluate full images and save per-image and mean scores."""
import csv
from pathlib import Path
from statistics import mean

import torch
from tqdm import tqdm

from .visualization import save_image, save_comparison
from src.baselines import bicubic_upscale


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    # Stable union of columns also supports optional/missing metrics.
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate(predict, loader, metrics, method, output_dir, device="cpu", limit=None, save_count=3):
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if save_count < 0:
        raise ValueError("save_count cannot be negative")
    output = Path(output_dir)
    rows = []
    for index, (lr, hr) in enumerate(tqdm(
        loader, desc=method, total=min(len(loader), limit) if limit else len(loader)
    )):
        lr, hr = lr.to(device), hr.to(device)
        sr = predict(lr).clamp(0, 1)
        scores = metrics.calculate(sr, hr)
        image_id = loader.dataset.image_ids[index]
        rows.append({"image_id": image_id, **scores})
        if index < save_count:
            save_image(sr, output / "images" / f"{image_id}.png")
            images = {"Bicubic": bicubic_upscale(lr)}
            if method != "bicubic":
                images["EDSR"] = sr
            images["Ground truth"] = hr
            save_comparison(images, output / "figures" / f"{image_id}.png")
        if limit is not None and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("No validation images evaluated.")
    summary = {
        "method": method, "n_images": len(rows), "color": metrics.color,
        "border": metrics.border, "quantization": "8-bit",
        "lpips_net": "alex-v0.1" if metrics.perceptual_model is not None else "disabled",
    }
    for key in ("psnr", "ssim", "lpips"):
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = mean(values) if values else None
    write_csv(output / "per_image.csv", rows)
    write_csv(output / "summary.csv", [summary])
    return summary
