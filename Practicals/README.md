# Image Processing Practicals

Complete set of **11 Image Processing practicals** (Python, OpenCV, NumPy, Matplotlib, scikit-image, PyWavelets)
for the Image Processing subject at **L. D. College of Engineering**.
Every practical is a self-contained notebook that runs on **Google Colab** or **Jupyter** without any editing.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](../LICENSE)

## Student details

- **Name:** Ajay Muniya
- **Programme:** M.Tech Software Engineering
- **Institute:** L. D. College of Engineering, Ahmedabad
- **Subject:** Image Processing

## 2026 Research-Inspired Mini Project

[Research-Inspired Adaptive Low-Light Image Enhancement](Mini_Project/Research_Inspired_Low_Light_Enhancement_2026) — adaptive gamma, fuzzy-inspired luminance mapping, CLAHE and detail refinement. Includes Python CLI, notebook and 2026 literature notes.

Run:
```bash
cd Mini_Project/Research_Inspired_Low_Light_Enhancement_2026
pip install -r requirements.txt
python main.py
``

## Practicals

| # | Topic | Folder | Run |
|---|-------|--------|-----|
| 1 | Sampling and quantization | [`Practical_01_Sampling_Quantization`](Practical_01_Sampling_Quantization) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_01_Sampling_Quantization/practical_01.ipynb) |
| 2 | Brightness, threshold, negative, log and power-law | [`Practical_02_Image_Enhancement`](Practical_02_Image_Enhancement) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_02_Image_Enhancement/practical_02.ipynb) |
| 3 | Histogram equalization, specification, CLAHE | [`Practical_03_Histogram_Processing`](Practical_03_Histogram_Processing) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_03_Histogram_Processing/practical_03.ipynb) |
| 4 | Smoothing, sharpening and order-statistics filters | [`Practical_04_Spatial_Filters`](Practical_04_Spatial_Filters) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_04_Spatial_Filters/practical_04.ipynb) |
| 5 | Ideal / Butterworth / Gaussian low-pass and high-pass | [`Practical_05_Frequency_Domain_Filters`](Practical_05_Frequency_Domain_Filters) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_05_Frequency_Domain_Filters/practical_05.ipynb) |
| 6 | Arithmetic, geometric, harmonic, contra-harmonic mean filters | [`Practical_06_Noise_Removal_Mean_Filters`](Practical_06_Noise_Removal_Mean_Filters) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_06_Noise_Removal_Mean_Filters/practical_06.ipynb) |
| 7 | Translation, scaling, rotation, shrinking, zooming | [`Practical_07_Geometric_Transformations`](Practical_07_Geometric_Transformations) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_07_Geometric_Transformations/practical_07.ipynb) |
| 8 | 2-D DWT, multi-level decomposition, compression | [`Practical_08_Wavelet_Transform`](Practical_08_Wavelet_Transform) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_08_Wavelet_Transform/practical_08.ipynb) |
| 9 | 8x8 block DCT compression with quantization | [`Practical_09_DCT_Compression`](Practical_09_DCT_Compression) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_09_DCT_Compression/practical_09.ipynb) |
| 10 | Erosion, dilation, opening, closing, boundary extraction | [`Practical_10_Morphological_Operations`](Practical_10_Morphological_Operations) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_10_Morphological_Operations/practical_10.ipynb) |
| 11 | Thresholding, edge-based and colour (RGB/HSV) segmentation | [`Practical_11_Image_Segmentation`](Practical_11_Image_Segmentation) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_11_Image_Segmentation/practical_11.ipynb) |

All 11 in one notebook: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/IP_All_Practicals_Combined.ipynb)

## Repository structure

```
Practicals/
├── README.md
├── requirements.txt
├── IP_All_Practicals_Combined.ipynb
├── images/                      shared sample images
└── Practical_XX_<Topic>/
    ├── practical_XX.ipynb       notebook (aim, code, output, conclusion)
    ├── practical_XX.py          same code as a plain script
    └── outputs/                 saved figures (fig_01.png, ...)
```

## How to run

**Google Colab (no installation):** click an *Open in Colab* button above and choose *Runtime -> Run all*.
The first cell is a set-up cell: it finds `images/` or, when opened straight from GitHub, creates the sample images
automatically (nothing to download or upload).

**Locally (Jupyter / VS Code):**
```bash
git clone https://github.com/Ajay230520/Image-Processing.git
cd Image-Processing/Practicals
pip install -r requirements.txt
jupyter notebook
```
Open any `practical_XX.ipynb` and run all cells, or run a script: `python Practicals/Practical_01_Sampling_Quantization/practical_01.py`.

## Sample images

| File | Used in | Description |
|------|---------|-------------|
| `images/spider.webp` | 1, 9, 11 | Spider-Man image |
| `images/cat_face.webp` | 2, 4 | Cat face |
| `images/corgi.webp` | 3 | Corgi image |
| `images/math_cat.webp` | 3, 10 | Math cat |
| `images/soldier.webp` | 5 | Soldier image |
| `images/hacker_dog.webp` | 6 | Hacker dog |
| `images/man_glasses.webp` | 7 | Man with glasses |
| `images/gamer_cat.webp` | 8 | Gamer cat |
| `images/cat_coder.webp` | - | Cat coder |
| `images/boy_chips.webp` | - | Boy with chips |
| `images/man_board.webp` | - | Man at a board |
| `images/dino.webp` | - | Dinosaur |
| `images/hacker_frog.webp` | - | Hacker frog |
| `images/pixel_boy.webp` | - | Pixel boy |

To use your own picture, replace the referenced file in `Practicals/images/` with the same short filename.

## Notes
* Figures shown by each notebook are also saved to an `outputs/` folder.
* Practical 8 needs `PyWavelets` (installed automatically if missing).

## License
Released under the [MIT License](../LICENSE).
