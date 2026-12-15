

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
    """
    Locate the shared practical image folder.
    Checks for a real image file instead of accepting an empty /content/images folder.
    If the notebook was downloaded without its assets, fetches the required image
    from this repository into Practicals/images.
    """
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    candidates = [
        os.path.join(here, "..", "images"),
        os.path.join(here, "images"),
        os.path.join(os.getcwd(), "Practicals", "images"),
        os.path.join(os.getcwd(), "images"),
        os.path.join(os.getcwd(), "..", "Practicals", "images"),
        "/content/Practicals/images",
        "/content/IP_Practicals/images",
        "/content/images",
    ]

    checked = []
    for candidate in candidates:
        candidate = os.path.abspath(candidate)
        if candidate not in checked:
            checked.append(candidate)
        # An existing but empty folder is NOT a valid image directory.
        if os.path.isfile(os.path.join(candidate, "spider.webp")):
            return candidate

    # Standard Google Colab/repository fallback.
    image_dir = os.path.abspath(os.path.join(os.getcwd(), "Practicals", "images"))
    os.makedirs(image_dir, exist_ok=True)
    bootstrap = os.path.join(image_dir, "spider.webp")
    if not os.path.isfile(bootstrap):
        import urllib.request
        image_url = (
            "https://raw.githubusercontent.com/Ajay230520/Image-Processing/"
            "images/meme-image-refresh/Practicals/images/spider.webp"
        )
        try:
            urllib.request.urlretrieve(image_url, bootstrap)
        except Exception as exc:
            raise FileNotFoundError(
                "Could not locate the practical images. Expected the repository's "
                "Practicals/images folder. In Colab, clone "
                "https://github.com/Ajay230520/Image-Processing and run the notebook "
                "from the repository root. Checked: " + ", ".join(checked)
            ) from exc
    return image_dir


IMG_DIR = find_images_dir()


def image_path(filename):
    """Return a verified image path; download the asset if it is absent locally."""
    path = os.path.join(IMG_DIR, filename)
    if os.path.isfile(path):
        return path

    import urllib.request
    image_url = (
        "https://raw.githubusercontent.com/Ajay230520/Image-Processing/"
        "images/meme-image-refresh/Practicals/images/" + filename
    )
    try:
        os.makedirs(IMG_DIR, exist_ok=True)
        urllib.request.urlretrieve(image_url, path)
    except Exception as exc:
        raise FileNotFoundError(
            f"Required image '{filename}' is not available locally and could not "
            f"be downloaded. Expected location: {path}. Check the repository's "
            "Practicals/images folder and your internet connection."
        ) from exc

    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise FileNotFoundError(
            f"Image download did not produce a valid file: {path}"
        )
    return path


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
