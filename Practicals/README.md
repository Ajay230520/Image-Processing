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

## Mini Projects

| Project | Folder | Run |
|---|---|---|
| Low-Light Image Enhancement using CLAHE | [Mini_Project/Low_Light_Image_Enhancement_CLAHE](Mini_Project/Low_Light_Image_Enhancement_CLAHE) | `python main.py` |

The mini-project folder contains a self-contained script, Jupyter notebook, dependencies, experiment metrics and review-paper references. It runs with a bundled scikit-image sample image; no manual image download is needed.

## Practicals

| # | Topic | Folder | Run |
|---|-------|--------|-----|
| 1 | Sampling and quantization | [`Practical_01_Sampling_Quantization`](Practical_01_Sampling_Quantization) | [Open in Colab](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_01_Sampling_Quantization/practical_01.ipynb) |
| 2 | Brightness, threshold, negative, log and power-law | [`Practical_02_Image_Enhancement`](Practical_02_Image_Enhancement) | [Open in Colab](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_02_Image_Enhancement/practical_02.ipynb) |
| 3 | Histogram equalization, specification, CLAHE | [`Practical_03_Histogram_Processing`](Practical_03_Histogram_Processing) | [Open in Colab](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_03_Histogram_Processing/practical_03.ipynb) |
| 4 | Smoothing, sharpening and order-statistics filters | [`Practical_04_Spatial_Filters`](Practical_04_Spatial_Filters) | [Open in Colab](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_04_Spatial_Filters/practical_04.ipynb) |
| 5 | Ideal / Butterworth / Gaussian low-pass and high-pass | [`Practical_05_Frequency_Domain_Filters`](Practical_05_Frequency_Domain_Filters) | [Open in Colab](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_05_Frequency_Domain_Filters/practical_05.ipynb) |
| 6 | Arithmetic, geometric, harmonic, contra-harmonic mean filters | [`Practical_06_Noise_Removal_Mean_Filters`](Practical_06_Noise_Removal_Mean_Filters) | [Open in Colab](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_06_Noise_Removal_Mean_Filters/practical_06.ipynb) |
| 7 | Translation, scaling, rotation, shrinking, zooming | [`Practical_07_Geometric_Transformations`](Practical_07_Geometric_Transformations) | [Open in Colab](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_07_Geometric_Transformations/practical_07.ipynb) |
| 8 | 2-D DWT, multi-level decomposition, compression | [`Practical_08_Wavelet_Transform`](Practical_08_Wavelet_Transform) | [Open in Colab](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_08_Wavelet_Transform/practical_08.ipynb) |
| 9 | 8x8 block DCT compression with quantization | [`Practical_09_DCT_Compression`](Practical_09_DCT_Compression) | [Open in Colab](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_09_DCT_Compression/practical_09.ipynb) |
| 10 | Erosion, dilation, opening, closing, boundary extraction | [`Practical_10_Morphological_Operations`](Practical_10_Morphological_Operations) | [Open in Colab](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_10_Morphological_Operations/practical_10.ipynb) |
| 11 | Thresholding, edge-based and colour (RGB/HSV) segmentation | [`Practical_11_Image_Segmentation`](Practical_11_Image_Segmentation) | [Open in Colab](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/Practical_11_Image_Segmentation/practical_11.ipynb) |

All 11 in one notebook: [Open combined notebook in Colab](https://colab.research.google.com/github/Ajay230520/Image-Processing/blob/main/Practicals/IP_All_Practicals_Combined.ipynb)

## Repository structure

```text
Practicals/
├── README.md
├── requirements.txt
├── IP_All_Practicals_Combined.ipynb
├── images/
├── Mini_Project/
│   └── Low_Light_Image_Enhancement_CLAHE/
│       ├── README.md
│       ├── main.py
│       ├── low_light_clahe.ipynb
│       ├── requirements.txt
│       ├── review_paper.md
│       └── outputs/
└── Practical_XX_<Topic>/
```

## How to run practicals

**Google Colab:** Open a practical notebook and choose **Runtime -> Run all**.

**Locally (Jupyter / VS Code):**
```bash
git clone https://github.com/Ajay230520/Image-Processing.git
cd Image-Processing/Practicals
pip install -r requirements.txt
jupyter notebook
```

## How to run the CLAHE mini-project

```bash
cd Mini_Project/Low_Light_Image_Enhancement_CLAHE
pip install -r requirements.txt
python main.py
```

The script creates its own repeatable sample input from scikit-image. Use `python main.py --input path/to/image.jpg` to test another image.

## License
Released under the [MIT License](../LICENSE).
