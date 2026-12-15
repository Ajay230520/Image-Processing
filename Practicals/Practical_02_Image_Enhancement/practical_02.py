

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
