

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

def make_images(d):
    """Create all sample images used by the practicals (offline, no download needed)."""
    os.makedirs(d, exist_ok=True)
    jpg = [cv2.IMWRITE_JPEG_QUALITY, 95]
    cv2.imwrite(os.path.join(d, "ipimage.jpg"), data.camera(), jpg)
    gray = cv2.cvtColor(data.chelsea(), cv2.COLOR_RGB2GRAY).astype(np.float64)
    low = np.uint8(100 + 0.25 * gray)
    cv2.imwrite(os.path.join(d, "ipimage2.jpeg"), low, jpg)
    horse = data.horse().astype(np.uint8) * 255
    if np.mean(horse == 255) > 0.5:
        horse = 255 - horse
    cv2.imwrite(os.path.join(d, "horse_binary.png"), horse)
    rng = np.random.default_rng(0)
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
if IMG_DIR is None:
    IMG_DIR = os.path.abspath("images")
    make_images(IMG_DIR)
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
def show(images, titles, cols=3):
    rows = int(np.ceil(len(images) / cols))
    plt.figure(figsize=(4 * cols, 4 * rows))
    for i, (im, t) in enumerate(zip(images, titles), 1):
        plt.subplot(rows, cols, i)
        plt.imshow(im, cmap="gray", vmin=0, vmax=255)
        plt.title(t, fontsize=10)
        plt.axis("off")
    plt.tight_layout()
    plt.show()

def to_u8(a):
    return np.clip(a, 0, 255).astype(np.uint8)

def salt_pepper(img, amount=0.05):
    out = img.copy()
    r = np.random.rand(*img.shape)
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out

def order_filter(img, k=3, mode="median"):
    pad = k // 2
    p = np.pad(img, pad, mode="reflect")

    stack = np.stack([p[i:i + img.shape[0], j:j + img.shape[1]]
                      for i in range(k) for j in range(k)])
    if mode == "median":
        return np.median(stack, axis=0).astype(np.uint8)
    if mode == "min":
        return stack.min(axis=0)
    if mode == "max":
        return stack.max(axis=0)
    raise ValueError(mode)

np.random.seed(0)
imgpath = os.path.join(IMG_DIR, "ipimage.jpg")
img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
f = img.astype(np.float64)

print("a) Smoothening filters")
box3 = cv2.blur(img, (3, 3))
box9 = cv2.blur(img, (9, 9))
gauss = cv2.GaussianBlur(img, (9, 9), sigmaX=2)

w_kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16
weighted = cv2.filter2D(img, -1, w_kernel)
show([img, box3, box9, weighted, gauss],
     ["Original", "Box 3x3", "Box 9x9", "Weighted 3x3", "Gaussian 9x9 (sigma=2)"])

print("\n")

print("b) Sharpening filters")
lap_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
lap = cv2.filter2D(f, cv2.CV_64F, lap_kernel)
sharp_lap = to_u8(f - lap)
blur = cv2.GaussianBlur(f, (9, 9), 2)
mask = f - blur
unsharp = to_u8(f + 1.0 * mask)
highboost = to_u8(f + 2.5 * mask)
sx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3)
sy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3)
grad = to_u8(np.hypot(sx, sy))
show([img, to_u8(lap + 128), sharp_lap, unsharp, highboost, grad],
     ["Original", "Laplacian (+128)", "Original - Laplacian",
      "Unsharp mask (k=1)", "High-boost (k=2.5)", "Sobel gradient magnitude"])

print("\n")

print("c) Order-statistics filters")
noisy = salt_pepper(img, 0.08)
show([noisy,
      cv2.blur(noisy, (3, 3)),
      order_filter(noisy, 3, "median"),
      order_filter(noisy, 3, "min"),
      order_filter(noisy, 3, "max"),
      cv2.medianBlur(noisy, 3)],
     ["Salt & pepper noisy", "Mean 3x3 (for comparison)", "Median 3x3 (manual)",
      "Min 3x3 (removes salt)", "Max 3x3 (removes pepper)", "cv2.medianBlur 3x3"])
