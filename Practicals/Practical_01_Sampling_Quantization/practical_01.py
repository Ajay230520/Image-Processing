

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
def show(images, titles, cols=3):
    rows = int(np.ceil(len(images) / cols))
    plt.figure(figsize=(4 * cols, 4 * rows))
    for i, (im, t) in enumerate(zip(images, titles), 1):
        plt.subplot(rows, cols, i)
        plt.imshow(im, cmap="gray", vmin=0, vmax=255)
        plt.title(t)
        plt.axis("off")
    plt.tight_layout()
    plt.show()

def sample(img, k):
    """Spatial sampling: keep every k-th pixel in both directions."""
    return img[::k, ::k]

def quantize(img, bits):
    """Gray-level quantization to 2**bits levels (rescaled to 0..255 for display)."""
    levels = 2 ** bits
    step = 256 / levels
    q = np.floor(img / step)
    return np.uint8(q * (255 / (levels - 1)))

imgpath = image_path("spider.webp")
img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
h, w = img.shape
print(f"Original image: {w}x{h}, dtype={img.dtype}, gray levels=256\n")

factors = [1, 2, 4, 8, 16, 32]
sampled_imgs, titles = [], []
for k in factors:
    s = sample(img, k)
    print(f"Sampling factor {k:2d}: size = {s.shape[1]}x{s.shape[0]}")

    sampled_imgs.append(cv2.resize(s, (w, h), interpolation=cv2.INTER_NEAREST))
    titles.append(f"Sampled 1/{k}  ({s.shape[1]}x{s.shape[0]})")

show(sampled_imgs, titles)
print("\n")

bits_list = [8, 6, 4, 3, 2, 1]
quant_imgs, titles = [], []
for b in bits_list:
    q = quantize(img, b)
    mse = np.mean((img.astype(float) - q.astype(float)) ** 2)
    print(f"Quantization {b} bit ({2 ** b:3d} levels): MSE = {mse:.2f}")
    quant_imgs.append(q)
    titles.append(f"{b}-bit  ({2 ** b} levels)")

show(quant_imgs, titles)
