# Practical 11 - Aim:
# Write a program to implement image segmentation techniques using thresholding, edge-based segmentation, and colour-based segmentation using RGB and HSV colour models.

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
imgpath = os.path.join(IMG_DIR, "colour_shapes.png")
def make_sample():
    """Synthetic BGR image with coloured shapes on a light, noisy background."""
    rng = np.random.default_rng(0)
    img = np.full((400, 500, 3), (215, 225, 225), np.uint8)
    cv2.circle(img, (120, 120), 70, (30, 30, 210), -1)        # red   (BGR)
    cv2.rectangle(img, (260, 50), (440, 180), (40, 170, 40), -1)  # green
    cv2.circle(img, (130, 300), 60, (200, 60, 30), -1)        # blue
    cv2.ellipse(img, (350, 300), (80, 45), 20, 0, 360, (30, 200, 230), -1)  # yellow
    noise = rng.normal(0, 8, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)

def load_bgr():
    if os.path.isfile(imgpath):
        img = cv2.imread(imgpath, cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"Could not read image: {imgpath}")
        return img
    return make_sample()

def show(images, titles, cols=3):
    rows = int(np.ceil(len(images) / cols))
    plt.figure(figsize=(4 * cols, 3.6 * rows))
    for i, (im, t) in enumerate(zip(images, titles), 1):
        plt.subplot(rows, cols, i)
        if im.ndim == 2:
            plt.imshow(im, cmap="gray", vmin=0, vmax=255)
        else:
            plt.imshow(im)                   # expects RGB
        plt.title(t, fontsize=10)
        plt.axis("off")
    plt.tight_layout()
    plt.show()

bgr = load_bgr()
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
# ======================================================================
# 1) THRESHOLDING
# ======================================================================
print("Using Thresholding:-")
blur = cv2.GaussianBlur(gray, (5, 5), 0)
_, t_global = cv2.threshold(blur, 127, 255, cv2.THRESH_BINARY)
t_otsu_val, t_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
t_adapt = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 31, 5)

print(f"Otsu's threshold = {t_otsu_val:.0f}")
show([gray, t_global, t_otsu, t_adapt],
     ["Gray image", "Global threshold T=127", f"Otsu threshold T={t_otsu_val:.0f}",
      "Adaptive (Gaussian) threshold"], cols=4)

plt.figure(figsize=(5, 3))
plt.hist(gray.ravel(), bins=256, range=(0, 256))
plt.axvline(t_otsu_val, color="r", label="Otsu T")
plt.legend(); plt.title("Histogram"); plt.show()
# ======================================================================
# 2) EDGE-BASED SEGMENTATION
# ======================================================================
print("\nEdge based segmentation:-")
sx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
sy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
sobel = np.hypot(sx, sy)
sobel = np.uint8(255 * sobel / sobel.max())
_, sobel_bin = cv2.threshold(sobel, 40, 255, cv2.THRESH_BINARY)
log = cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 2), cv2.CV_64F, ksize=3)
log_vis = np.uint8(255 * (np.abs(log) / np.abs(log).max()))
canny = cv2.Canny(blur, 50, 150)
# Turn the Canny edges into regions: close gaps, then fill the contours
closed = cv2.morphologyEx(canny, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = [c for c in contours if cv2.contourArea(c) > 300]
region_mask = np.zeros_like(gray)
cv2.drawContours(region_mask, contours, -1, 255, thickness=cv2.FILLED)
overlay = rgb.copy()
cv2.drawContours(overlay, contours, -1, (255, 0, 255), 2)
show([sobel, sobel_bin, log_vis, canny, region_mask, overlay],
     ["Sobel gradient magnitude", "Sobel + threshold", "Laplacian of Gaussian",
      "Canny edges", "Regions from Canny contours", "Contours on image"])

# ======================================================================
# 3) COLOUR-BASED SEGMENTATION
# ======================================================================
# ---- (a) RGB model: Euclidean distance to a reference colour ------------
print("\nColour based segmentation:-")
TARGET_RGB = (210, 30, 30)        # reference colour (R, G, B) -> red
RGB_RADIUS = 90                   # how far from the reference colour is accepted
dist = np.linalg.norm(rgb.astype(np.float32) - np.array(TARGET_RGB, np.float32), axis=2)
mask_rgb = (dist < RGB_RADIUS).astype(np.uint8) * 255
seg_rgb = cv2.bitwise_and(rgb, rgb, mask=mask_rgb)
# Simple per-channel rule version (R high, G and B low)
R, G, B = [rgb[:, :, i].astype(int) for i in range(3)]
mask_rgb_rule = (((R > 150) & (G < 100) & (B < 100)) * 255).astype(np.uint8)
# ---- (b) HSV model: threshold hue (+ saturation/value) -------------------
# OpenCV ranges: H 0-179, S 0-255, V 0-255.  Red wraps around, so use two ranges.
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
TARGET_HSV_RANGES = [((0, 100, 70), (10, 255, 255)),
                     ((170, 100, 70), (179, 255, 255))]

mask_hsv = np.zeros(gray.shape, np.uint8)
for lo, hi in TARGET_HSV_RANGES:
    mask_hsv |= cv2.inRange(hsv, np.array(lo), np.array(hi))

mask_hsv = cv2.morphologyEx(mask_hsv, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
seg_hsv = cv2.bitwise_and(rgb, rgb, mask=mask_hsv)
show([rgb, mask_rgb, seg_rgb, mask_rgb_rule, mask_hsv, seg_hsv],
     ["Original", "RGB: distance mask", "RGB: segmented", "RGB: channel-rule mask",
      "HSV: hue mask (red)", "HSV: segmented"])

# ---- (c) Segment every colour with HSV hue ranges -----------------------
COLOURS = {                       # name: (lower HSV, upper HSV)
    "green":  ((40, 80, 50), (85, 255, 255)),
    "blue":   ((95, 80, 50), (130, 255, 255)),
    "yellow": ((20, 80, 70), (35, 255, 255)),
}
imgs, titles = [rgb], ["Original"]
for name, (lo, hi) in COLOURS.items():
    m = cv2.inRange(hsv, np.array(lo), np.array(hi))
    imgs.append(cv2.bitwise_and(rgb, rgb, mask=m))
    titles.append(f"HSV: {name}")

show(imgs, titles, cols=4)
# ---- (d) Show the HSV channels (why HSV makes colour segmentation easier) -
h, s, v = cv2.split(hsv)
show([rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2], h, s, v],
     ["R channel", "G channel", "B channel", "Hue", "Saturation", "Value"])
