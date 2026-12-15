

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

imgpath = image_path("spiderman.webp")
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
