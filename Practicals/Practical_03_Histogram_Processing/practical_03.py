# Practical 3 - Aim:
# Write a program to perform Histogram equalization and histogram processing.

# ===================== SET-UP  (run this cell first) =====================
import os, sys, glob, subprocess

try:
    import pywt
except ImportError:                      # PyWavelets is only needed for Practical 8
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "PyWavelets"])
    import pywt

import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import data

try:                                     # keep notebook size small (plain PNG instead of retina PNG)
    from matplotlib_inline.backend_inline import set_matplotlib_formats
    set_matplotlib_formats("png")
except Exception:
    pass
plt.rcParams["figure.dpi"] = 80          # sharp enough on screen, keeps files small
plt.rcParams["savefig.dpi"] = 80

def make_images(d):
    """Create all sample images used by the practicals (offline, no download needed)."""
    os.makedirs(d, exist_ok=True)
    jpg = [cv2.IMWRITE_JPEG_QUALITY, 95]
    cv2.imwrite(os.path.join(d, "ipimage.jpg"), data.camera(), jpg)              # general gray image
    gray = cv2.cvtColor(data.chelsea(), cv2.COLOR_RGB2GRAY).astype(np.float64)
    low = np.uint8(100 + 0.25 * gray)                                             # low-contrast image (range ~100-164)
    cv2.imwrite(os.path.join(d, "ipimage2.jpeg"), low, jpg)
    horse = data.horse().astype(np.uint8) * 255                                   # binary silhouette (morphology)
    if np.mean(horse == 255) > 0.5:
        horse = 255 - horse
    cv2.imwrite(os.path.join(d, "horse_binary.png"), horse)
    rng = np.random.default_rng(0)                                                # colour shapes
    im = np.full((400, 500, 3), (215, 225, 225), np.uint8)
    cv2.circle(im, (120, 120), 70, (30, 30, 210), -1)
    cv2.rectangle(im, (260, 50), (440, 180), (40, 170, 40), -1)
    cv2.circle(im, (130, 300), 60, (200, 60, 30), -1)
    cv2.ellipse(im, (350, 300), (80, 45), 20, 0, 360, (30, 200, 230), -1)
    im = np.clip(im + rng.normal(0, 8, im.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(d, "colour_shapes.png"), im)

def find_images_dir():
    here = os.getcwd()
    cands = [os.path.join(here, "images"), os.path.join(here, "..", "images"),
             "/content/IP_Practicals/images", "/content/images",
             "/content/drive/MyDrive/IP_Practicals/images"]
    cands += glob.glob("/content/**/images", recursive=True)
    for c in cands:
        if os.path.isfile(os.path.join(c, "ipimage.jpg")) and os.path.isfile(os.path.join(c, "colour_shapes.png")):
            return os.path.abspath(c)
    return None

IMG_DIR = find_images_dir()
if IMG_DIR is None:                      # images folder not uploaded -> regenerate it automatically
    IMG_DIR = os.path.abspath("images")
    make_images(IMG_DIR)
print("Using images from:", IMG_DIR)

# every figure shown below is also saved in ./outputs  (handy for the practical file)
OUT_DIR = os.path.join(os.getcwd(), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
_n_fig = [0]
_orig_show = plt.show
def _show(*args, **kwargs):
    _n_fig[0] += 1
    plt.gcf().savefig(os.path.join(OUT_DIR, "fig_%02d.png" % _n_fig[0]), dpi=100, bbox_inches="tight")
    _orig_show(*args, **kwargs)
plt.show = _show
# =========================================================================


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
    # for each source level, find the target level with the closest CDF value
    lut = np.searchsorted(tgt_cdf, src_cdf).clip(0, 255).astype(np.uint8)
    return lut[img]

imgpath = os.path.join(IMG_DIR, "ipimage.jpg")
imgpath2 = os.path.join(IMG_DIR, "ipimage2.jpeg")
original = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
secondone = cv2.imread(imgpath2, cv2.IMREAD_GRAYSCALE)
# Target histogram for specification: a Gaussian bump centred at 128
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
# Images
plt.figure(figsize=(12, 8))
for i, (im, t) in enumerate(results, 1):
    plt.subplot(2, 3, i)
    plt.imshow(im, cmap="gray", vmin=0, vmax=255)
    plt.title(t, fontsize=10)
    plt.axis("off")

plt.tight_layout()
plt.show()
# Their histograms and the CDFs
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
