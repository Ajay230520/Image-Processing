# Practical 1 - Aim:
# Write a program to read the image and perform sampling and quantization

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
    q = np.floor(img / step)                      # level index 0 .. levels-1
    return np.uint8(q * (255 / (levels - 1)))

imgpath = os.path.join(IMG_DIR, "ipimage.jpg")
img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
h, w = img.shape
print(f"Original image: {w}x{h}, dtype={img.dtype}, gray levels=256\n")
# ---- Sampling -------------------------------------------------------------
factors = [1, 2, 4, 8, 16, 32]
sampled_imgs, titles = [], []
for k in factors:
    s = sample(img, k)
    print(f"Sampling factor {k:2d}: size = {s.shape[1]}x{s.shape[0]}")
    # Blow back up to original size with nearest neighbour so the loss of
    # spatial resolution (blockiness / checkerboard effect) becomes visible.
    sampled_imgs.append(cv2.resize(s, (w, h), interpolation=cv2.INTER_NEAREST))
    titles.append(f"Sampled 1/{k}  ({s.shape[1]}x{s.shape[0]})")

show(sampled_imgs, titles)
print("\n")
# ---- Quantization ---------------------------------------------------------
bits_list = [8, 6, 4, 3, 2, 1]
quant_imgs, titles = [], []
for b in bits_list:
    q = quantize(img, b)
    mse = np.mean((img.astype(float) - q.astype(float)) ** 2)
    print(f"Quantization {b} bit ({2 ** b:3d} levels): MSE = {mse:.2f}")
    quant_imgs.append(q)
    titles.append(f"{b}-bit  ({2 ** b} levels)")

show(quant_imgs, titles)
