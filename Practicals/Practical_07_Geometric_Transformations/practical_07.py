# Practical 7 - Aim:
# Write a program to perform following geometric transformation of image:- Translation, Scaling, Rotation, Shrinking, and Zooming.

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
        plt.title(t, fontsize=10)
        plt.axis("off")
    plt.tight_layout()
    plt.show()

def translate(img, tx, ty):
    """[x'; y'] = [1 0 tx; 0 1 ty] [x; y; 1]"""
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

def rotate(img, angle, scale=1.0, expand=False):
    """Rotate about the image centre (positive angle = counter-clockwise)."""
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    if not expand:
        return cv2.warpAffine(img, M, (w, h))
    # enlarge the canvas so that no corner is cut off
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh))

def scale(img, fx, fy, interp=cv2.INTER_LINEAR):
    return cv2.resize(img, None, fx=fx, fy=fy, interpolation=interp)

def shrink(img, factor, interp=cv2.INTER_AREA):
    """Shrinking: reduce the image size by `factor` (>1)."""
    return cv2.resize(img, None, fx=1 / factor, fy=1 / factor, interpolation=interp)

def zoom(img, factor, interp=cv2.INTER_LINEAR):
    """Zooming: magnify the central region by `factor`, keeping the output size."""
    h, w = img.shape
    ch, cw = int(h / factor), int(w / factor)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    crop = img[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(crop, (w, h), interpolation=interp)

imgpath = os.path.join(IMG_DIR, "ipimage.jpg")
img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
h, w = img.shape
# 1. Translation
print("Translation:-")
show([img, translate(img, 80, 40), translate(img, -60, -100)],
     ["Original", "Translate (+80, +40)", "Translate (-60, -100)"])

# 2. Scaling (non-uniform allowed)
print("\nScaling:-")
show([img, scale(img, 1.5, 1.5), scale(img, 0.5, 1.0), scale(img, 1.0, 1.5)],
     [f"Original {w}x{h}", "Scale 1.5x, 1.5x", "Scale 0.5x (x), 1x (y)", "Scale 1x (x), 1.5x (y)"],
     cols=4)

# 3. Rotation
print("\nRotation:-")
show([img, rotate(img, 30), rotate(img, 90), rotate(img, -45, expand=True)],
     ["Original", "Rotate 30 deg (cropped)", "Rotate 90 deg", "Rotate -45 deg (canvas expanded)"],
     cols=4)

# 4. Shrinking (and the effect of the interpolation / anti-aliasing)
print("\nShrinking:-")
small_area = shrink(img, 4, cv2.INTER_AREA)
small_near = shrink(img, 4, cv2.INTER_NEAREST)
show([small_area, small_near, shrink(img, 2)],
     [f"Shrink 4x (INTER_AREA) {small_area.shape[1]}x{small_area.shape[0]}",
      "Shrink 4x (nearest)", "Shrink 2x"])

# 5. Zooming: nearest neighbour vs bilinear vs bicubic
print("\nZooming:-")
show([zoom(img, 3, cv2.INTER_NEAREST), zoom(img, 3, cv2.INTER_LINEAR), zoom(img, 3, cv2.INTER_CUBIC)],
     ["Zoom 3x - nearest neighbour", "Zoom 3x - bilinear", "Zoom 3x - bicubic"])

# 6. Combined transform: single affine matrix = rotation + scale + translation
print("\nMixed:-")
M = cv2.getRotationMatrix2D((w / 2, h / 2), 20, 0.8)
M[:, 2] += (40, 30)
combined = cv2.warpAffine(img, M, (w, h))
show([img, combined], ["Original", "Rotate 20 deg + scale 0.8 + translate (40, 30)"], cols=2)
