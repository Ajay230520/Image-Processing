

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
import pywt
import matplotlib.pyplot as plt
from skimage import data
def normalise(a):
    a = np.abs(a)
    return np.uint8(255 * a / (a.max() + 1e-9))

imgpath = image_path("gamer_cat.webp")
img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE).astype(np.float64)
WAVELET = "haar"

LL, (LH, HL, HH) = pywt.dwt2(img, WAVELET)
plt.figure(figsize=(10, 10))
parts = [(LL, "LL  (approximation)"), (LH, "LH  (horizontal detail)"),
         (HL, "HL  (vertical detail)"), (HH, "HH  (diagonal detail)")]

for i, (c, t) in enumerate(parts, 1):
    plt.subplot(2, 2, i)

    plt.imshow(c if i == 1 else normalise(c), cmap="gray")
    plt.title(f"{t}  {c.shape}")
    plt.axis("off")

plt.suptitle(f"Single-level DWT ({WAVELET})")
plt.tight_layout()
plt.show()

recon = pywt.idwt2((LL, (LH, HL, HH)), WAVELET)
print("\nMax reconstruction error (1 level):", np.abs(img - recon[:img.shape[0], :img.shape[1]]).max())

LEVELS = 3
coeffs = pywt.wavedec2(img, WAVELET, level=LEVELS)
arr, slices = pywt.coeffs_to_array(coeffs)

vis = np.log1p(np.abs(arr))
cA_shape = coeffs[0].shape
vis[:cA_shape[0], :cA_shape[1]] = np.abs(arr[:cA_shape[0], :cA_shape[1]]) / np.abs(arr).max() * vis.max()
plt.figure(figsize=(7, 7))
plt.imshow(vis, cmap="gray")
plt.title(f"{LEVELS}-level DWT coefficient pyramid")
plt.axis("off")
plt.show()
recon_multi = pywt.waverec2(coeffs, WAVELET)
print(f"\nMax reconstruction error ({LEVELS} levels):",
      np.abs(img - recon_multi[:img.shape[0], :img.shape[1]]).max())

def compress(coeffs, keep_fraction):
    arr, slices = pywt.coeffs_to_array(coeffs)
    thr = np.quantile(np.abs(arr), 1 - keep_fraction)
    arr_t = pywt.threshold(arr, thr, mode="hard")
    c_t = pywt.array_to_coeffs(arr_t, slices, output_format="wavedec2")
    return pywt.waverec2(c_t, WAVELET), arr_t

def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(255 ** 2 / mse)

fractions = [1.0, 0.20, 0.05, 0.01]
plt.figure(figsize=(14, 4))
for i, f in enumerate(fractions, 1):
    rec, arr_t = compress(coeffs, f)
    rec = np.clip(rec[:img.shape[0], :img.shape[1]], 0, 255)
    plt.subplot(1, len(fractions), i)
    plt.imshow(rec, cmap="gray", vmin=0, vmax=255)
    plt.title(f"keep {int(f * 100)}% coeffs\nPSNR={psnr(img, rec):.1f} dB")
    plt.axis("off")

plt.tight_layout()
plt.show()
