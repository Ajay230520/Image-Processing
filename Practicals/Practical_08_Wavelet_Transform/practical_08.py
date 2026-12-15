# Practical 8 - Aim:
# Write a program to perform digital wavelet transform to an image.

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
import pywt
import matplotlib.pyplot as plt
from skimage import data
def normalise(a):
    a = np.abs(a)
    return np.uint8(255 * a / (a.max() + 1e-9))

imgpath = os.path.join(IMG_DIR, "ipimage.jpg")
img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE).astype(np.float64)
WAVELET = "haar"          # try 'db2', 'db4', 'sym4', 'bior1.3' ...
# ---------------- Single-level 2-D DWT ---------------------------------
LL, (LH, HL, HH) = pywt.dwt2(img, WAVELET)
plt.figure(figsize=(10, 10))
parts = [(LL, "LL  (approximation)"), (LH, "LH  (horizontal detail)"),
         (HL, "HL  (vertical detail)"), (HH, "HH  (diagonal detail)")]

for i, (c, t) in enumerate(parts, 1):
    plt.subplot(2, 2, i)
    # detail sub-bands are mostly near zero, so display their magnitude
    plt.imshow(c if i == 1 else normalise(c), cmap="gray")
    plt.title(f"{t}  {c.shape}")
    plt.axis("off")

plt.suptitle(f"Single-level DWT ({WAVELET})")
plt.tight_layout()
plt.show()
# ---------------- Reconstruction ----------------------------------------
recon = pywt.idwt2((LL, (LH, HL, HH)), WAVELET)
print("\nMax reconstruction error (1 level):", np.abs(img - recon[:img.shape[0], :img.shape[1]]).max())
# ---------------- Multi-level decomposition (standard pyramid layout) ---
LEVELS = 3
coeffs = pywt.wavedec2(img, WAVELET, level=LEVELS)
arr, slices = pywt.coeffs_to_array(coeffs)
# Show details with log-scaling so that the finer levels are visible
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

# ---------------- Simple compression by thresholding --------------------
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
