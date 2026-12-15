# Practical 2 - Aim:
# Write a program to read an 8-bit image and then apply different image enhancement techniques:
# a) Brightness improvement
# b) Brightness reduction
# c) Thresholding
# d) Negative of an image
# e) Log transformation
# f) Power Law transformation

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
def to_u8(a):
    return np.clip(a, 0, 255).astype(np.uint8)

def brighten(img, c=60):
    """s = r + c"""
    return to_u8(img.astype(np.int16) + c)

def darken(img, c=60):
    """s = r - c"""
    return to_u8(img.astype(np.int16) - c)

def threshold(img, t=128):
    """s = 255 if r >= t else 0"""
    return np.where(img >= t, 255, 0).astype(np.uint8)

def negative(img):
    """s = (L-1) - r"""
    return 255 - img

def log_transform(img):
    """s = c * log(1 + r),  c chosen so that max output is 255"""
    c = 255 / np.log(1 + int(img.max()))
    return to_u8(c * np.log1p(img.astype(np.float64)))

def power_law(img, gamma, c=1.0):
    """s = c * 255 * (r/255)^gamma"""
    return to_u8(c * 255 * (img / 255.0) ** gamma)

imgpath = os.path.join(IMG_DIR, "ipimage.jpg")
img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
results = [
    (img, "Original"),
    (brighten(img), "a) Brightness +60"),
    (darken(img), "b) Brightness -60"),
    (threshold(img, 128), "c) Threshold T=128"),
    (negative(img), "d) Negative"),
    (log_transform(img), "e) Log transform"),
    (power_law(img, 0.4), "f) Power law  gamma=0.4"),
    (power_law(img, 1.0), "f) Power law  gamma=1.0"),
    (power_law(img, 2.2), "f) Power law  gamma=2.2"),
]
plt.figure(figsize=(12, 12))
for i, (im, t) in enumerate(results, 1):
    plt.subplot(3, 3, i)
    plt.imshow(im, cmap="gray", vmin=0, vmax=255)
    plt.title(t)
    plt.axis("off")

plt.tight_layout()
plt.show()
# Transfer curves (input intensity -> output intensity)
r = np.arange(256, dtype=np.uint8)
plt.figure(figsize=(6, 6))
plt.plot(r, brighten(r), label="r + 60")
plt.plot(r, darken(r), label="r - 60")
plt.plot(r, threshold(r), label="threshold 128")
plt.plot(r, negative(r), label="negative")
plt.plot(r, log_transform(r), label="log")
for g in (0.4, 2.2):
    plt.plot(r, power_law(r, g), label=f"gamma {g}")

plt.xlabel("input r")
plt.ylabel("output s")
plt.legend()
plt.grid(True)
plt.title("Intensity transformation curves")
plt.show()
