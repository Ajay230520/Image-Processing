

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
