

import os, sys, glob, subprocess

try:
    import pywt
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "PyWavelets"])
    import pywt

import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import data

try:
    from matplotlib_inline.backend_inline import set_matplotlib_formats
    set_matplotlib_formats("png")
except Exception:
    pass
plt.rcParams["figure.dpi"] = 80
plt.rcParams["savefig.dpi"] = 80

def find_images_dir():
    # Prefer an existing checkout folder. In Colab, create a writable cache folder;
    # image_path() will populate it from this repository when an asset is absent.
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    candidates = [
        os.path.join(here, "..", "images"),
        os.path.join(here, "images"),
        os.path.join(os.getcwd(), "Practicals", "images"),
        os.path.join(os.getcwd(), "images"),
        os.path.join(os.getcwd(), "..", "images"),
        "/content/Practicals/images",
        "/content/IP_Practicals/images",
        "/content/images",
    ]
    for candidate in candidates:
        if os.path.isdir(candidate):
            return os.path.abspath(candidate)
    target = "/content/Practicals/images" if os.path.isdir("/content") else os.path.abspath("Practicals/images")
    os.makedirs(target, exist_ok=True)
    return target

IMG_DIR = find_images_dir()
IMAGE_BASE_URL = "https://raw.githubusercontent.com/Ajay230520/Image-Processing/images/meme-image-refresh/Practicals/images/"

def image_path(filename):
    # Search known image locations first, then download the exact asset from GitHub.
    candidates = [
        os.path.join(IMG_DIR, filename),
        os.path.join(os.getcwd(), "Practicals", "images", filename),
        os.path.join(os.getcwd(), "images", filename),
        os.path.join("/content/Practicals/images", filename),
        os.path.join("/content/images", filename),
    ]
    for path in candidates:
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return path

    import urllib.request
    os.makedirs(IMG_DIR, exist_ok=True)
    target = os.path.join(IMG_DIR, filename)
    url = IMAGE_BASE_URL + filename
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Image-Processing-Practicals/1.0"})
        with urllib.request.urlopen(request, timeout=25) as response, open(target, "wb") as output:
            output.write(response.read())
        if not os.path.isfile(target) or os.path.getsize(target) == 0:
            raise IOError("Downloaded file is empty.")
        return target
    except Exception as exc:
        if os.path.exists(target):
            os.remove(target)
        raise FileNotFoundError(
            f"Image '{filename}' was not found locally and could not be downloaded. "
            f"Check the filename and internet access. Source: {url}. Details: {exc}"
        ) from exc

print("Using images from:", IMG_DIR)

OUT_DIR = os.path.join(os.getcwd(), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
_n_fig = [0]
_orig_show = plt.show
def _show(*args, **kwargs):
    _n_fig[0] += 1
    plt.gcf().savefig(os.path.join(OUT_DIR, "fig_%02d.png" % _n_fig[0]), dpi=100, bbox_inches="tight")
    _orig_show(*args, **kwargs)
plt.show = _show

import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import data
def histogram(img):
    return np.bincount(img.ravel(), minlength=256)

def equalize(img):
    """s_k = round( 255 * CDF(r_k) )"""
    pdf = histogram(img) / img.size
    cdf = np.cumsum(pdf)
    lut = np.round(255 * cdf).astype(np.uint8)
    return lut[img]

def contrast_stretch(img):
    """Linear stretch of [min, max] to [0, 255]."""
    lo, hi = float(img.min()), float(img.max())
    return np.uint8(255 * (img - lo) / (hi - lo))

def specify(img, target_pdf):
    """Histogram specification: make img's histogram look like target_pdf."""
    src_cdf = np.cumsum(histogram(img) / img.size)
    tgt_cdf = np.cumsum(target_pdf / target_pdf.sum())

    lut = np.searchsorted(tgt_cdf, src_cdf).clip(0, 255).astype(np.uint8)
    return lut[img]

imgpath = image_path("corgi.webp")
imgpath2 = image_path("math_cat.webp")
original = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
secondone = cv2.imread(imgpath2, cv2.IMREAD_GRAYSCALE)
secondone = cv2.convertScaleAbs(secondone, alpha=0.45, beta=90)  # create a low-contrast input from the supplied image

levels = np.arange(256)
target = np.exp(-((levels - 128) ** 2) / (2 * 40 ** 2))
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
results = [
    (secondone, "Low-contrast input"),
    (contrast_stretch(secondone), "Contrast stretching"),
    (equalize(secondone), "Histogram equalization (manual)"),
    (cv2.equalizeHist(secondone), "cv2.equalizeHist"),
    (specify(secondone, target), "Histogram specification (Gaussian)"),
    (clahe.apply(secondone), "CLAHE (adaptive)"),
]

plt.figure(figsize=(12, 8))
for i, (im, t) in enumerate(results, 1):
    plt.subplot(2, 3, i)
    plt.imshow(im, cmap="gray", vmin=0, vmax=255)
    plt.title(t, fontsize=10)
    plt.axis("off")

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
for i, (im, t) in enumerate(results, 1):
    plt.subplot(2, 3, i)
    h = histogram(im)
    plt.bar(levels, h, width=1.0)
    plt.twinx()
    plt.plot(levels, np.cumsum(h) / im.size, "r")
    plt.title(t, fontsize=9)
    plt.xlim(0, 255)

plt.tight_layout()
plt.show()
