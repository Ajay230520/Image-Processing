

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
def distance_grid(shape):
    """D(u,v): distance from the centre of the (shifted) frequency plane."""
    M, N = shape
    u = np.arange(M) - M / 2
    v = np.arange(N) - N / 2
    V, U = np.meshgrid(v, u)
    return np.sqrt(U ** 2 + V ** 2)

def lowpass(shape, d0, kind="ideal", n=2):
    D = distance_grid(shape)
    if kind == "ideal":
        return (D <= d0).astype(np.float64)
    if kind == "butterworth":
        return 1.0 / (1.0 + (D / d0) ** (2 * n))
    if kind == "gaussian":
        return np.exp(-(D ** 2) / (2 * d0 ** 2))
    raise ValueError(kind)

def highpass(shape, d0, kind="ideal", n=2):
    return 1.0 - lowpass(shape, d0, kind, n)

def apply_filter(F_shifted, H):
    G = F_shifted * H
    g = np.fft.ifft2(np.fft.ifftshift(G))
    return np.real(g)

def to_u8(a):
    return np.clip(a, 0, 255).astype(np.uint8)

imgpath = image_path("soldier.webp")
img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
F = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
spectrum = np.log1p(np.abs(F))
print("Image in frequency domain:-")
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1); plt.imshow(img, cmap="gray"); plt.title("Original"); plt.axis("off")
plt.subplot(1, 2, 2); plt.imshow(spectrum, cmap="gray"); plt.title("log(1+|F|) spectrum"); plt.axis("off")
plt.tight_layout(); plt.show()
D0_LOW = 30
D0_HIGH = 30
kinds = ["ideal", "butterworth", "gaussian"]

print("\nLow-pass filters")
plt.figure(figsize=(12, 8))
for i, kind in enumerate(kinds):
    H = lowpass(img.shape, D0_LOW, kind)
    out = apply_filter(F, H)
    plt.subplot(2, 3, i + 1); plt.imshow(H, cmap="gray"); plt.title(f"{kind} LPF  (D0={D0_LOW})"); plt.axis("off")
    plt.subplot(2, 3, i + 4); plt.imshow(to_u8(out), cmap="gray", vmin=0, vmax=255)
    plt.title("Result (blurred" + (", ringing" if kind == "ideal" else "") + ")"); plt.axis("off")

plt.tight_layout(); plt.show()

print("\nHigh-pass filters")
plt.figure(figsize=(12, 8))
for i, kind in enumerate(kinds):
    H = highpass(img.shape, D0_HIGH, kind)
    out = apply_filter(F, H)
    plt.subplot(2, 3, i + 1); plt.imshow(H, cmap="gray"); plt.title(f"{kind} HPF  (D0={D0_HIGH})"); plt.axis("off")

    plt.subplot(2, 3, i + 4); plt.imshow(to_u8(out + 128), cmap="gray", vmin=0, vmax=255)
    plt.title("Result (edges / details)"); plt.axis("off")

plt.tight_layout(); plt.show()

print("\nHigh-frequency emphasis")
H_hfe = 0.5 + 1.5 * highpass(img.shape, 30, "gaussian")
sharp = apply_filter(F, H_hfe)
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1); plt.imshow(img, cmap="gray"); plt.title("Original"); plt.axis("off")
plt.subplot(1, 2, 2); plt.imshow(to_u8(sharp), cmap="gray", vmin=0, vmax=255)
plt.title("High-frequency emphasis"); plt.axis("off")
plt.tight_layout(); plt.show()
