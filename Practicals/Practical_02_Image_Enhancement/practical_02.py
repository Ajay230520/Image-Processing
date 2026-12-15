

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

imgpath = image_path("cat_face.webp")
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
