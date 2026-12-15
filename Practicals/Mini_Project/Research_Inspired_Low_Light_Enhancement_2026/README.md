# Research-Inspired Low-Light Image Enhancement (2026)

A small, CPU-friendly Image Processing mini-project inspired by 2026 literature on low-light enhancement. It implements a transparent classical pipeline using adaptive gamma correction, a fuzzy-inspired intensity mapping, CLAHE and detail refinement. It does **not** claim to reproduce any cited paper's complete algorithm.

## Why this project?

Recent 2026 research highlights three practical issues in low-light enhancement: local contrast improvement, colour/brightness consistency, and preserving details while avoiding noise amplification. This project turns those ideas into a simple implementation that can be explained in an Image Processing practical.

## Pipeline

1. Read a colour image and convert it to CIELAB.
2. Estimate a gamma value from the average luminance and brighten the L channel.
3. Apply a simple fuzzy-inspired nonlinear intensity mapping to the normalized luminance.
4. Apply CLAHE to improve local contrast.
5. Apply mild bilateral smoothing and unsharp-mask detail refinement.
6. Replace only the L channel and convert back to BGR/RGB to preserve chroma as much as possible.

The fuzzy-inspired mapping is an educational simplification. It is **not** the Pythagorean interval-valued fuzzy formulation from Maheswari & Jagatheswari (2026).

## Run locally

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
# macOS/Linux
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

Default execution uses a sample image included with scikit-image; no manual download is required. Output files are written to `outputs/`.

## Run with your own image

```bash
python main.py --input path/to/night_photo.jpg
```

Optional parameters:

```bash
python main.py --input night.jpg --clip-limit 2.0 --tile-grid 8 --detail 0.35
```

## Outputs

- `outputs/input.png`
- `outputs/adaptive_gamma.png`
- `outputs/clahe_baseline.png`
- `outputs/research_inspired.png`
- `outputs/comparison.png`
- `outputs/metrics.csv`

Metrics for an unpaired real image are descriptive no-reference indicators: mean luminance, luminance standard deviation, Shannon entropy, edge strength and colourfulness. They do not prove that an image is perceptually better. If a paired well-exposed reference is supplied with `--reference`, PSNR and SSIM are also computed.

```bash
python main.py --input low.jpg --reference normal_exposure.jpg
```

## Research basis and scope

See [research_notes.md](research_notes.md) for a reading guide to 2026 publications, their main contributions, limitations and the exact ideas adopted here.

## Limitations

- This is a classical image-processing project, not a trained deep-learning model.
- The adaptive gamma estimate is heuristic.
- The fuzzy mapping is simplified and should not be described as the exact Pythagorean fuzzy method in the 2026 PLOS ONE paper.
- CLAHE and sharpening can amplify noise; inspect outputs and adjust parameters.
- No universal superiority is claimed. Evaluate several real images and report both visual and numerical observations.

## References

1. Zheng, Y. et al. (2026). “A comprehensive review of low-light image enhancement methods.” *Signal Processing: Image Communication*, 140, 117435. https://doi.org/10.1016/j.image.2025.117435
2. Maheswari, S. & Jagatheswari, S. (2026). “Enhancing low contrast color images via pythagorean interval-valued fuzzy sets and CLAHE.” *PLOS ONE*, 21(8), e0354362. https://doi.org/10.1371/journal.pone.0354362
3. Xu, S. et al. (2026). “Towards fast and effective low-light image enhancement via adaptive Gamma correction and detail refinement.” *Journal of Visual Communication and Image Representation*, 116, 104724. https://doi.org/10.1016/j.jvcir.2026.104724
4. Cao, X. & Wang, Y. (2026). “A low-light image enhancement method based on deep learning.” *PLOS ONE*, 21(12), e0363662. https://doi.org/10.1371/journal.pone.0363662
