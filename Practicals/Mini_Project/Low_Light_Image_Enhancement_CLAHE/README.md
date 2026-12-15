# Low-Light Image Enhancement using CLAHE

A runnable Image Processing mini-project for M.Tech Semester I. It compares gamma correction, global histogram equalization and Contrast Limited Adaptive Histogram Equalization (CLAHE) on a reproducible low-light test image.

## Quick start

```bash
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

No image download or upload is needed. By default, the project uses the sample camera image bundled with scikit-image and creates a controlled low-light input. Results are saved in `outputs/`.

## Use your own image

```bash
python main.py --input path/to/your_image.jpg
```

The image is converted to grayscale and treated as the reference. The script simulates low illumination and applies the same enhancement methods.

## Run the notebook

Open `low_light_clahe.ipynb` in Jupyter or Google Colab and run all cells. The notebook uses the same reproducible sample image.

## Project structure

```text
Low_Light_Image_Enhancement_CLAHE/
├── README.md
├── main.py
├── low_light_clahe.ipynb
├── requirements.txt
├── review_paper.md
└── outputs/
    └── metrics.csv
```

## Method

1. Load a grayscale reference image and resize it to 256 × 256.
2. Simulate low illumination with a power-law transformation (gamma = 2.2).
3. Apply gamma correction, global histogram equalization and CLAHE to the same dark input.
4. Compare outputs against the original reference using PSNR and SSIM.
5. Save enhanced images, a comparison figure and metrics in `outputs/`.

Default CLAHE settings: `clipLimit=2.0`, `tileGridSize=(8, 8)`.

## Interpretation and limitations

The default dark image is synthetically generated. Since the darkening uses a known gamma transformation, inverse gamma correction can reverse much of it and may score higher than CLAHE on PSNR/SSIM. CLAHE is studied for local contrast adaptation, not presented as a guaranteed winner. One test image and full-reference metrics are not sufficient to establish general superiority. Test genuine low-light photographs for a stronger evaluation.

## Review paper

See [review_paper.md](review_paper.md) for a recent open-access review relevant to low-light image and video enhancement.

## References

- K. Zuiderveld, “Contrast Limited Adaptive Histogram Equalization,” *Graphics Gems IV*, Academic Press, 1994, pp. 474–485.
- R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018.
- [OpenCV documentation](https://docs.opencv.org/)
- [scikit-image documentation](https://scikit-image.org/docs/)
