"""Research-inspired low-light enhancement mini-project.

This is a transparent classical pipeline inspired by 2026 literature.
It is not an exact reproduction of any published method.

Run:
    python main.py
    python main.py --input path/to/low_light.jpg
    python main.py --input low.jpg --reference normal_exposure.jpg
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from skimage import data, img_as_ubyte
from skimage.measure import shannon_entropy
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_image(path: str | None) -> np.ndarray:
    if path:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        return image
    # Built-in sample keeps the default run offline and reproducible.
    rgb = img_as_ubyte(data.astronaut())
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    dark_l = np.uint8(np.clip((l.astype(np.float32) / 255.0) ** 2.2 * 255, 0, 255))
    return cv2.cvtColor(cv2.merge((dark_l, a, b)), cv2.COLOR_LAB2BGR)


def adaptive_gamma(l_channel: np.ndarray) -> tuple[np.ndarray, float]:
    """Brighten according to average luminance; lower mean -> stronger lift."""
    mean_luma = float(np.mean(l_channel)) / 255.0
    mean_luma = max(mean_luma, 1e-4)
    gamma = float(np.clip(np.log(0.52) / np.log(mean_luma), 0.55, 1.15))
    corrected = np.uint8(
        np.clip((l_channel.astype(np.float32) / 255.0) ** gamma * 255.0, 0, 255)
    )
    return corrected, gamma


def fuzzy_inspired_mapping(l_channel: np.ndarray, strength: float = 0.35) -> np.ndarray:
    """A simple membership-inspired shadow lift, not a Pythagorean fuzzy model."""
    x = l_channel.astype(np.float32) / 255.0
    # Smoothly lift mid/dark intensities while keeping endpoints fixed.
    mapped = x + strength * x * (1.0 - x) * (1.0 - x)
    return np.uint8(np.clip(mapped * 255.0, 0, 255))


def clahe_enhance(l_channel: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    op = cv2.createCLAHE(
        clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid)
    )
    return op.apply(l_channel)


def refine_details(l_channel: np.ndarray, amount: float = 0.35) -> np.ndarray:
    """Mild denoising followed by unsharp masking."""
    smooth = cv2.bilateralFilter(l_channel, d=5, sigmaColor=25, sigmaSpace=25)
    blurred = cv2.GaussianBlur(smooth, (0, 0), sigmaX=1.0)
    sharp = cv2.addWeighted(smooth, 1.0 + amount, blurred, -amount, 0)
    return np.uint8(np.clip(sharp, 0, 255))


def colourfulness(bgr: np.ndarray) -> float:
    b, g, r = cv2.split(bgr.astype(np.float32))
    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    return float(np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
                 + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2))


def describe(image: np.ndarray) -> dict[str, float]:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l = lab[:, :, 0]
    edges = cv2.Laplacian(l, cv2.CV_64F)
    return {
        "mean_luminance": float(np.mean(l)),
        "luminance_std": float(np.std(l)),
        "entropy_bits": float(shannon_entropy(l)),
        "edge_strength": float(np.mean(np.abs(edges))),
        "colourfulness": colourfulness(image),
    }


def enhance(image: np.ndarray, clip_limit: float, tile_grid: int,
            detail_amount: float) -> tuple[dict[str, np.ndarray], float]:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    gamma_l, gamma_value = adaptive_gamma(l)
    fuzzy_l = fuzzy_inspired_mapping(gamma_l)
    clahe_l = clahe_enhance(fuzzy_l, clip_limit, tile_grid)
    refined_l = refine_details(clahe_l, detail_amount)

    gamma_bgr = cv2.cvtColor(cv2.merge((gamma_l, a, b)), cv2.COLOR_LAB2BGR)
    clahe_bgr = cv2.cvtColor(cv2.merge((clahe_enhance(l, clip_limit, tile_grid), a, b)),
                             cv2.COLOR_LAB2BGR)
    proposed_bgr = cv2.cvtColor(cv2.merge((refined_l, a, b)), cv2.COLOR_LAB2BGR)

    return {
        "adaptive_gamma": gamma_bgr,
        "clahe_baseline": clahe_bgr,
        "research_inspired": proposed_bgr,
    }, gamma_value


def main() -> None:
    parser = argparse.ArgumentParser(description="Research-inspired low-light enhancement")
    parser.add_argument("--input", help="Path to a low-light colour image")
    parser.add_argument("--reference", help="Optional paired well-exposed reference image")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--clip-limit", type=float, default=2.0)
    parser.add_argument("--tile-grid", type=int, default=8)
    parser.add_argument("--detail", type=float, default=0.35)
    args = parser.parse_args()

    if args.clip_limit <= 0 or args.tile_grid < 2 or not (0 <= args.detail <= 1):
        parser.error("clip-limit must be positive, tile-grid >= 2, detail in [0, 1]")

    image = load_image(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs, gamma_value = enhance(image, args.clip_limit, args.tile_grid, args.detail)
    cv2.imwrite(str(output_dir / "input.png"), image)
    for name, result in outputs.items():
        cv2.imwrite(str(output_dir / f"{name}.png"), result)

    panel_names = ["Input"] + [name.replace("_", " ").title() for name in outputs]
    panel_images = [image] + list(outputs.values())
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(panel_images), figsize=(14, 3.5))
    for ax, name, result in zip(axes, panel_names, panel_images):
        ax.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    rows = []
    for name, result in [("input", image), *outputs.items()]:
        row = {"method": name, **describe(result)}
        rows.append(row)

    reference = None
    if args.reference:
        reference = cv2.imread(args.reference, cv2.IMREAD_COLOR)
        if reference is None:
            raise FileNotFoundError(f"Cannot read reference image: {args.reference}")
        if reference.shape[:2] != image.shape[:2]:
            reference = cv2.resize(reference, (image.shape[1], image.shape[0]))
        for row, (_, result) in zip(rows[1:], outputs.items()):
            row["psnr_db"] = peak_signal_noise_ratio(
                cv2.cvtColor(reference, cv2.COLOR_BGR2RGB),
                cv2.cvtColor(result, cv2.COLOR_BGR2RGB), data_range=255
            )
            row["ssim"] = structural_similarity(
                cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(result, cv2.COLOR_BGR2GRAY), data_range=255
            )

    fieldnames = list(rows[0].keys())
    if reference is not None:
        fieldnames.extend(["psnr_db", "ssim"])
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Adaptive gamma selected: {gamma_value:.3f}")
    print(f"Results saved in: {output_dir.resolve()}")
    print("Metrics are descriptive indicators; higher entropy/contrast is not always better.")


if __name__ == "__main__":
    main()
