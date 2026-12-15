# Practical 5 - Aim:
# Write a program to demonstrate low pass and high pass filters in frequency domain.

# ===================== SET-UP  (run this cell first) =====================
import os, sys, glob, subprocess

try:
    import pywt
except ImportError:                      # PyWavelets is only needed for Practical 8
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "PyWavelets"])
    import pywt

import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import data

try:                                     # keep notebook size small (plain PNG instead of retina PNG)
    from matplotlib_inline.backend_inline import set_matplotlib_formats
    set_matplotlib_formats("png")
except Exception:
    pass
plt.rcParams["figure.dpi"] = 80          # sharp enough on screen, keeps files small
plt.rcParams["savefig.dpi"] = 80

def make_images(d):
    """Create all sample images used by the practicals (offline, no download needed)."""
    os.makedirs(d, exist_ok=True)
    jpg = [cv2.IMWRITE_JPEG_QUALITY, 95]
    cv2.imwrite(os.path.join(d, "ipimage.jpg"), data.camera(), jpg)              # general gray image
    gray = cv2.cvtColor(data.chelsea(), cv2.COLOR_RGB2GRAY).astype(np.float64)
    low = np.uint8(100 + 0.25 * gray)                                             # low-contrast image (range ~100-164)
    cv2.imwrite(os.path.join(d, "ipimage2.jpeg"), low, jpg)
    horse = data.horse().astype(np.uint8) * 255                                   # binary silhouette (morphology)
    if np.mean(horse == 255) > 0.5:
        horse = 255 - horse
    cv2.imwrite(os.path.join(d, "horse_binary.png"), horse)
    rng = np.random.default_rng(0)                                                # colour shapes
    im = np.full((400, 500, 3), (215, 225, 225), np.uint8)
    cv2.circle(im, (120, 120), 70, (30, 30, 210), -1)
    cv2.rectangle(im, (260, 50), (440, 180), (40, 170, 40), -1)
    cv2.circle(im, (130, 300), 60, (200, 60, 30), -1)
    cv2.ellipse(im, (350, 300), (80, 45), 20, 0, 360, (30, 200, 230), -1)
    im = np.clip(im + rng.normal(0, 8, im.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(d, "colour_shapes.png"), im)

def find_images_dir():
    here = os.getcwd()
    cands = [os.path.join(here, "images"), os.path.join(here, "..", "images"),
             "/content/IP_Practicals/images", "/content/images",
             "/content/drive/MyDrive/IP_Practicals/images"]
    cands += glob.glob("/content/**/images", recursive=True)
    for c in cands:
        if os.path.isfile(os.path.join(c, "ipimage.jpg")) and os.path.isfile(os.path.join(c, "colour_shapes.png")):
            return os.path.abspath(c)
    return None

IMG_DIR = find_images_dir()
if IMG_DIR is None:                      # images folder not uploaded -> regenerate it automatically
    IMG_DIR = os.path.abspath("images")
    make_images(IMG_DIR)
print("Using images from:", IMG_DIR)

# every figure shown below is also saved in ./outputs  (handy for the practical file)
OUT_DIR = os.path.join(os.getcwd(), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
_n_fig = [0]
_orig_show = plt.show
def _show(*args, **kwargs):
    _n_fig[0] += 1
    plt.gcf().savefig(os.path.join(OUT_DIR, "fig_%02d.png" % _n_fig[0]), dpi=100, bbox_inches="tight")
    _orig_show(*args, **kwargs)
plt.show = _show
# =========================================================================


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
    return 1.0 - lowpass(shape, d0, kind, n)      # H_hp = 1 - H_lp

def apply_filter(F_shifted, H):
    G = F_shifted * H
    g = np.fft.ifft2(np.fft.ifftshift(G))
    return np.real(g)

def to_u8(a):
    return np.clip(a, 0, 255).astype(np.uint8)

imgpath = os.path.join(IMG_DIR, "ipimage.jpg")
img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
F = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
spectrum = np.log1p(np.abs(F))
print("Image in frequency domain:-")
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1); plt.imshow(img, cmap="gray"); plt.title("Original"); plt.axis("off")
plt.subplot(1, 2, 2); plt.imshow(spectrum, cmap="gray"); plt.title("log(1+|F|) spectrum"); plt.axis("off")
plt.tight_layout(); plt.show()
D0_LOW = 30       # cut-off for low-pass filters
D0_HIGH = 30      # cut-off for high-pass filters
kinds = ["ideal", "butterworth", "gaussian"]
# ---- Low-pass ----------------------------------------------------------
print("\nLow-pass filters")
plt.figure(figsize=(12, 8))
for i, kind in enumerate(kinds):
    H = lowpass(img.shape, D0_LOW, kind)
    out = apply_filter(F, H)
    plt.subplot(2, 3, i + 1); plt.imshow(H, cmap="gray"); plt.title(f"{kind} LPF  (D0={D0_LOW})"); plt.axis("off")
    plt.subplot(2, 3, i + 4); plt.imshow(to_u8(out), cmap="gray", vmin=0, vmax=255)
    plt.title("Result (blurred" + (", ringing" if kind == "ideal" else "") + ")"); plt.axis("off")

plt.tight_layout(); plt.show()
# ---- High-pass ---------------------------------------------------------
print("\nHigh-pass filters")
plt.figure(figsize=(12, 8))
for i, kind in enumerate(kinds):
    H = highpass(img.shape, D0_HIGH, kind)
    out = apply_filter(F, H)
    plt.subplot(2, 3, i + 1); plt.imshow(H, cmap="gray"); plt.title(f"{kind} HPF  (D0={D0_HIGH})"); plt.axis("off")
    # high-pass output has negative values and zero mean -> shift for display
    plt.subplot(2, 3, i + 4); plt.imshow(to_u8(out + 128), cmap="gray", vmin=0, vmax=255)
    plt.title("Result (edges / details)"); plt.axis("off")

plt.tight_layout(); plt.show()
# ---- High-frequency emphasis (sharpening in the frequency domain) -------
print("\nHigh-frequency emphasis")
H_hfe = 0.5 + 1.5 * highpass(img.shape, 30, "gaussian")
sharp = apply_filter(F, H_hfe)
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1); plt.imshow(img, cmap="gray"); plt.title("Original"); plt.axis("off")
plt.subplot(1, 2, 2); plt.imshow(to_u8(sharp), cmap="gray", vmin=0, vmax=255)
plt.title("High-frequency emphasis"); plt.axis("off")
plt.tight_layout(); plt.show()
