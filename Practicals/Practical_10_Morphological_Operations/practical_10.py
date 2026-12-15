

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
imgpath = os.path.join(IMG_DIR, "horse_binary.png")
def load_binary():
    """Return a uint8 image with values {0, 255}, objects = 255."""
    if os.path.isfile(imgpath):
        gray = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            sys.exit(f"Could not read image: {imgpath}")
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        bw = data.horse().astype(np.uint8) * 255
    if np.mean(bw == 255) > 0.5:
        bw = 255 - bw
    return bw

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

def add_speckle_and_holes(bw, p=0.01):
    """Add white specks outside the object and black holes inside it."""
    np.random.seed(0)
    noisy = bw.copy()
    r = np.random.rand(*bw.shape)
    noisy[(r < p) & (bw == 0)] = 255
    noisy[(r < p) & (bw == 255)] = 0
    return noisy

SE = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
print("Structuring element:\n", SE)
bw = load_binary()

erosion = cv2.erode(bw, SE)
dilation = cv2.dilate(bw, SE)
opening = cv2.morphologyEx(bw, cv2.MORPH_OPEN, SE)
closing = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, SE)
show([bw, erosion, dilation, opening, closing],
     ["Binary image A", "Erosion  A (-) B", "Dilation  A (+) B",
      "Opening  (A (-) B) (+) B", "Closing  (A (+) B) (-) B"])

noisy = add_speckle_and_holes(bw)
show([noisy,
      cv2.morphologyEx(noisy, cv2.MORPH_OPEN, SE),
      cv2.morphologyEx(noisy, cv2.MORPH_CLOSE, SE),
      cv2.morphologyEx(cv2.morphologyEx(noisy, cv2.MORPH_OPEN, SE), cv2.MORPH_CLOSE, SE)],
     ["Noisy image", "Opening (removes white specks)", "Closing (fills black holes)",
      "Opening then closing"], cols=4)

SE3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
boundary = cv2.subtract(bw, cv2.erode(bw, SE3))
boundary_thick = cv2.subtract(bw, cv2.erode(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))))
external = cv2.subtract(cv2.dilate(bw, SE3), bw)
gradient = cv2.morphologyEx(bw, cv2.MORPH_GRADIENT, SE3)
show([bw, boundary, boundary_thick, external, gradient],
     ["Original", "Boundary  A - (A (-) B), B=3x3", "Boundary with B=7x7 (thicker)",
      "External boundary (A (+) B) - A", "Morphological gradient"])
