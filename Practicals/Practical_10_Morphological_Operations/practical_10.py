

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
    # Works when launched from the repository root, the practical folder, or Colab.
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    candidates = [
        os.path.join(here, "..", "images"),
        os.path.join(here, "images"),
        os.path.join(os.getcwd(), "Practicals", "images"),
        os.path.join(os.getcwd(), "images"),
        os.path.join(os.getcwd(), "..", "images"),
        "/content/IP_Practicals/images",
        "/content/images",
    ]
    for candidate in candidates:
        if os.path.isdir(candidate):
            return os.path.abspath(candidate)
    raise FileNotFoundError(
        "Could not find Practicals/images. Place the supplied image files in the repository's Practicals/images folder."
    )

IMG_DIR = find_images_dir()
def image_path(filename):
    path = os.path.join(IMG_DIR, filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Required practical image is missing: {path}. Add the supplied image to Practicals/images."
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
imgpath = image_path("math_cat.webp")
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
