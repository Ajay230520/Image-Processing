# Practical 6 - Aim:
# Write a program to clean noise using arithmetic mean, geometric mean, harmonic and contra-harmonic mean filters.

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
EPS = 1e-6
# ------------------------- noise models -----------------------------------
def gaussian_noise(g, sigma=0.08):
    return np.clip(g + np.random.normal(0, sigma, g.shape), 0, 1)

def salt_noise(g, p=0.05):
    out = g.copy()
    out[np.random.rand(*g.shape) < p] = 1.0
    return out

def pepper_noise(g, p=0.05):
    out = g.copy()
    out[np.random.rand(*g.shape) < p] = 0.0
    return out

# ------------------------- mean filters (g in [0,1]) ----------------------
def arithmetic_mean(g, k=3):
    """f = (1/mn) * sum g"""
    return cv2.blur(g, (k, k))

def geometric_mean(g, k=3):
    """f = (prod g)^(1/mn)  = exp(mean(log g))"""
    return np.exp(cv2.blur(np.log(g + EPS), (k, k)))

def harmonic_mean(g, k=3):
    """f = mn / sum(1/g)"""
    return 1.0 / cv2.blur(1.0 / (g + EPS), (k, k))

def contraharmonic_mean(g, Q, k=3):
    """f = sum g^(Q+1) / sum g^Q   (Q>0 removes pepper, Q<0 removes salt)"""
    gg = g + EPS
    return cv2.blur(gg ** (Q + 1), (k, k)) / cv2.blur(gg ** Q, (k, k))

def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)

def show(images, titles, cols=3):
    rows = int(np.ceil(len(images) / cols))
    plt.figure(figsize=(4 * cols, 4 * rows))
    for i, (im, t) in enumerate(zip(images, titles), 1):
        plt.subplot(rows, cols, i)
        plt.imshow(np.clip(im, 0, 1), cmap="gray", vmin=0, vmax=1)
        plt.title(t, fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    plt.show()

np.random.seed(1)
imgpath = os.path.join(IMG_DIR, "ipimage.jpg")
clean = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE).astype(np.float64) / 255.0
# -------- Case 1: Gaussian noise -> arithmetic / geometric / harmonic ------
print("Treating Gaussian noise:-")
g = gaussian_noise(clean)
outs = [arithmetic_mean(g), geometric_mean(g), harmonic_mean(g)]
names = ["Arithmetic", "Geometric", "Harmonic"]
show([clean, g] + outs,
     ["Original", f"Gaussian noise  PSNR={psnr(clean, g):.1f} dB"] +
     [f"{n}  PSNR={psnr(clean, o):.1f} dB" for n, o in zip(names, outs)], cols=5)

# -------- Case 2: Salt noise -> harmonic and contra-harmonic Q<0 -----------
print("\nTreating Salt noise:-")
s = salt_noise(clean)
h_s = harmonic_mean(s)
c_neg = contraharmonic_mean(s, Q=-1.5)
c_pos_wrong = contraharmonic_mean(s, Q=1.5)
show([s, arithmetic_mean(s), h_s, c_neg, c_pos_wrong],
     ["Salt noise", "Arithmetic", "Harmonic", "Contra-harmonic Q=-1.5 (good)",
      "Contra-harmonic Q=+1.5 (wrong sign)"], cols=5)

# -------- Case 3: Pepper noise -> contra-harmonic Q>0 ----------------------
print("\nTreating Pepper noise:-")
p = pepper_noise(clean)
c_pos = contraharmonic_mean(p, Q=1.5)
c_neg_wrong = contraharmonic_mean(p, Q=-1.5)
show([p, arithmetic_mean(p), harmonic_mean(p), c_pos, c_neg_wrong],
     ["Pepper noise", "Arithmetic", "Harmonic (fails on pepper)",
      "Contra-harmonic Q=+1.5 (good)", "Contra-harmonic Q=-1.5 (wrong sign)"], cols=5)

print("Salt   : PSNR noisy=%.1f  harmonic=%.1f  contra(Q=-1.5)=%.1f" %
      (psnr(clean, s), psnr(clean, h_s), psnr(clean, c_neg)))

print("Pepper : PSNR noisy=%.1f  contra(Q=+1.5)=%.1f" % (psnr(clean, p), psnr(clean, c_pos)))
