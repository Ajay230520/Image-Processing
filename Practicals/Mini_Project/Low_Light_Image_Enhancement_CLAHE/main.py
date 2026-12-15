"""Low-light image enhancement using CLAHE.

Run with the built-in reproducible sample:
    python main.py

Run with your own reference image:
    python main.py --input path/to/image.jpg
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from skimage import data, img_as_ubyte
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_reference(image_path: str | None, size: int) -> np.ndarray:
    if image_path:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(
                f"Could not read '{image_path}'. Check the path and image format."
            )
    else:
        # Sample image ships with scikit-image; no external download is required.
        image = img_as_ubyte(data.camera())
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def enhance(reference: np.ndarray, gamma_value: float,
            clip_limit: float, tile_grid: int) -> dict[str, np.ndarray]:
    low_light = np.uint8(np.clip(
        (reference.astype(np.float32) / 255.0) ** gamma_value * 255, 0, 255
    ))
    gamma_corrected = np.uint8(np.clip(
        (low_light.astype(np.float32) / 255.0) ** (1.0 / gamma_value) * 255, 0, 255
    ))
    global_equalized = cv2.equalizeHist(low_light)
    clahe_filter = cv2.createCLAHE(
        clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid)
    )
    return {
        "low_light_input": low_light,
        "gamma_correction": gamma_corrected,
        "global_histogram_equalization": global_equalized,
        "clahe_enhanced": clahe_filter.apply(low_light),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Enhance low-light images with CLAHE.")
    parser.add_argument("--input", help="Optional grayscale/RGB input image.")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=2.2)
    parser.add_argument("--clip-limit", type=float, default=2.0)
    parser.add_argument("--tile-grid", type=int, default=8)
    args = parser.parse_args()

    if args.size < 32 or args.gamma <= 0 or args.clip_limit <= 0 or args.tile_grid < 2:
        parser.error("size must be >=32; gamma/clip-limit positive; tile-grid >=2")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = load_reference(args.input, args.size)
    results = enhance(reference, args.gamma, args.clip_limit, args.tile_grid)
    cv2.imwrite(str(output_dir / "reference.png"), reference)

    rows = []
    for name, image in results.items():
        cv2.imwrite(str(output_dir / f"{name}.png"), image)
        psnr = peak_signal_noise_ratio(reference, image, data_range=255)
        ssim = structural_similarity(reference, image, data_range=255)
        rows.append((name, psnr, ssim))

    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "psnr_db", "ssim"])
        writer.writerows((n, f"{p:.4f}", f"{s:.6f}") for n, p, s in rows)

    try:
        import matplotlib.pyplot as plt

        panels = [("Reference", reference)] + [
            (name.replace("_", " ").title(), image) for name, image in results.items()
        ]
        fig, axes = plt.subplots(1, len(panels), figsize=(13, 3))
        for axis, (title, image) in zip(axes, panels):
            axis.imshow(image, cmap="gray", vmin=0, vmax=255)
            axis.set_title(title, fontsize=8)
            axis.axis("off")
        fig.tight_layout()
        fig.savefig(output_dir / "comparison.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        print("Matplotlib not installed; skipping comparison.png")

    print("\nEnhancement completed. Results:", output_dir.resolve())
    print("\nMethod                              PSNR (dB)    SSIM")
    for name, psnr, ssim in rows:
        print(f"{name:35s} {psnr:9.2f}  {ssim:.4f}")
    print("\nPSNR/SSIM are full-reference metrics, not complete measures of visual quality.")


if __name__ == "__main__":
    main()
