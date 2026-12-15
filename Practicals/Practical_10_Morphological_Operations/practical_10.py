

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
