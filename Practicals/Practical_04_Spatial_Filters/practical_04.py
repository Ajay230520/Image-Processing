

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
imgpath = image_path("cat_face.webp")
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
