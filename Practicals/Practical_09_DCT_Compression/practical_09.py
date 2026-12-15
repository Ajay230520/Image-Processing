# Practical 9 - Aim:
# Write a program to implement image compression using DCT Transform.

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
# Standard JPEG luminance quantization table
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
    H, W = h - h % 8, w - w % 8                       # crop to multiple of 8
    shifted = img[:H, :W].astype(np.float32) - 128    # level shift
    Q = quant_matrix(quality)
    rec = np.zeros_like(shifted)
    nonzero = 0
    for i in range(0, H, 8):
        for j in range(0, W, 8):
            block = shifted[i:i + 8, j:j + 8]
            coeff = cv2.dct(block)                    # forward 8x8 DCT
            q = np.round(coeff / Q)                   # quantization (lossy step)
            nonzero += np.count_nonzero(q)
            rec[i:i + 8, j:j + 8] = cv2.idct(q * Q)   # dequantize + inverse DCT
    rec = np.clip(rec + 128, 0, 255).astype(np.uint8)
    ratio = (H * W) / max(nonzero, 1)                 # crude compression ratio
    return rec, ratio

imgpath = os.path.join(IMG_DIR, "ipimage.jpg")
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
# ---- Look at one block: pixels -> DCT -> quantized DCT ------------------
# pick the 8x8 block with the highest variance so the example is interesting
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
# ---- Simpler alternative: keep only the K largest-magnitude coefficients -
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
