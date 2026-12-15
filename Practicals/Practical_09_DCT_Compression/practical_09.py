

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

Q_BASE = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]], dtype=np.float32)

def quant_matrix(quality):
    """Scale the base table like libjpeg does (quality 1..100)."""
    quality = min(max(quality, 1), 100)
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    q = np.floor((Q_BASE * scale + 50) / 100)
    return np.clip(q, 1, 255).astype(np.float32)

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)

def dct_compress(img, quality):
    h, w = img.shape
    H, W = h - h % 8, w - w % 8
    shifted = img[:H, :W].astype(np.float32) - 128
    Q = quant_matrix(quality)
    rec = np.zeros_like(shifted)
    nonzero = 0
    for i in range(0, H, 8):
        for j in range(0, W, 8):
            block = shifted[i:i + 8, j:j + 8]
            coeff = cv2.dct(block)
            q = np.round(coeff / Q)
            nonzero += np.count_nonzero(q)
            rec[i:i + 8, j:j + 8] = cv2.idct(q * Q)
    rec = np.clip(rec + 128, 0, 255).astype(np.uint8)
    ratio = (H * W) / max(nonzero, 1)
    return rec, ratio

imgpath = image_path("spider.webp")
img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
h, w = img.shape
img = img[:h - h % 8, :w - w % 8]
qualities = [5, 20, 50, 80, 95]
plt.figure(figsize=(16, 4))
plt.subplot(1, len(qualities) + 1, 1)
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Original")
plt.axis("off")
for i, q in enumerate(qualities, 2):
    rec, ratio = dct_compress(img, q)
    print(f"quality={q:3d}  PSNR={psnr(img, rec):5.2f} dB   approx. compression ratio = {ratio:5.1f}:1")
    plt.subplot(1, len(qualities) + 1, i)
    plt.imshow(rec, cmap="gray", vmin=0, vmax=255)
    plt.title(f"Q={q}\nPSNR={psnr(img, rec):.1f} dB, CR~{ratio:.1f}:1", fontsize=9)
    plt.axis("off")

plt.tight_layout()
plt.show()

best, (bi, bj) = -1, (0, 0)
for i in range(0, img.shape[0], 8):
    for j in range(0, img.shape[1], 8):
        v = img[i:i + 8, j:j + 8].var()
        if v > best:
            best, (bi, bj) = v, (i, j)

blk = img[bi:bi + 8, bj:bj + 8].astype(np.float32) - 128
coef = cv2.dct(blk)
qm = quant_matrix(50)
np.set_printoptions(precision=1, suppress=True, linewidth=150)
print("\n8x8 pixel block (level shifted):\n", blk)
print("\nDCT coefficients (DC at top-left):\n", coef)
print("\nQuantized coefficients (quality 50):\n", np.round(coef / qm))

def keep_top_k(img, k):
    shifted = img.astype(np.float32) - 128
    H, W = shifted.shape
    rec = np.zeros_like(shifted)
    for i in range(0, H, 8):
        for j in range(0, W, 8):
            c = cv2.dct(shifted[i:i + 8, j:j + 8])
            thr = np.sort(np.abs(c).ravel())[-k]
            c[np.abs(c) < thr] = 0
            rec[i:i + 8, j:j + 8] = cv2.idct(c)
    return np.clip(rec + 128, 0, 255).astype(np.uint8)

plt.figure(figsize=(12, 4))
for i, k in enumerate([1, 3, 6, 15], 1):
    r = keep_top_k(img, k)
    plt.subplot(1, 4, i)
    plt.imshow(r, cmap="gray", vmin=0, vmax=255)
    plt.title(f"{k}/64 coeffs per block\nPSNR={psnr(img, r):.1f} dB", fontsize=9)
    plt.axis("off")

plt.tight_layout()
plt.show()
