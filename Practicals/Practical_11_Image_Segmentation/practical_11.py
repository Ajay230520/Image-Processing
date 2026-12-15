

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
    """Find the shared images folder; ignore empty folders and support Colab."""
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    candidates = [
        os.path.join(here, "..", "images"), os.path.join(here, "images"),
        os.path.join(os.getcwd(), "Practicals", "images"),
        os.path.join(os.getcwd(), "images"),
        os.path.join(os.getcwd(), "..", "Practicals", "images"),
        "/content/Practicals/images", "/content/IP_Practicals/images", "/content/images",
    ]
    checked = []
    for candidate in candidates:
        candidate = os.path.abspath(candidate)
        if candidate not in checked: checked.append(candidate)
        if os.path.isfile(os.path.join(candidate, "spider.webp")):
            return candidate
    image_dir = os.path.abspath(os.path.join(os.getcwd(), "Practicals", "images"))
    os.makedirs(image_dir, exist_ok=True)
    bootstrap = os.path.join(image_dir, "spider.webp")
    if not os.path.isfile(bootstrap):
        import urllib.request
        url = "https://raw.githubusercontent.com/Ajay230520/Image-Processing/images/meme-image-refresh/Practicals/images/spider.webp"
        try: urllib.request.urlretrieve(url, bootstrap)
        except Exception as exc:
            raise FileNotFoundError(
                "Practical images were not found. Clone https://github.com/Ajay230520/Image-Processing "
                "and run from its root. Checked: " + ", ".join(checked)
            ) from exc
    return image_dir

IMG_DIR = find_images_dir()

def image_path(filename):
    """Return an existing image or download the missing repository asset."""
    path = os.path.join(IMG_DIR, filename)
    if os.path.isfile(path): return path
    import urllib.request
    url = ("https://raw.githubusercontent.com/Ajay230520/Image-Processing/"
           "images/meme-image-refresh/Practicals/images/" + filename)
    try:
        os.makedirs(IMG_DIR, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    except Exception as exc:
        raise FileNotFoundError(
            f"Required image '{filename}' is missing and could not be downloaded. "
            f"Expected: {path}. Check the repository image folder and internet connection."
        ) from exc
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise FileNotFoundError(f"Image download produced an empty file: {path}")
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
imgpath = image_path("spider.webp")
def make_sample():
    """Synthetic BGR image with coloured shapes on a light, noisy background."""
    rng = np.random.default_rng(0)
    img = np.full((400, 500, 3), (215, 225, 225), np.uint8)
    cv2.circle(img, (120, 120), 70, (30, 30, 210), -1)
    cv2.rectangle(img, (260, 50), (440, 180), (40, 170, 40), -1)
    cv2.circle(img, (130, 300), 60, (200, 60, 30), -1)
    cv2.ellipse(img, (350, 300), (80, 45), 20, 0, 360, (30, 200, 230), -1)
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
            plt.imshow(im)
        plt.title(t, fontsize=10)
        plt.axis("off")
    plt.tight_layout()
    plt.show()

bgr = load_bgr()
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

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

print("\nEdge based segmentation:-")
sx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
sy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
sobel = np.hypot(sx, sy)
sobel = np.uint8(255 * sobel / sobel.max())
_, sobel_bin = cv2.threshold(sobel, 40, 255, cv2.THRESH_BINARY)
log = cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 2), cv2.CV_64F, ksize=3)
log_vis = np.uint8(255 * (np.abs(log) / np.abs(log).max()))
canny = cv2.Canny(blur, 50, 150)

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

print("\nColour based segmentation:-")
TARGET_RGB = (210, 30, 30)
RGB_RADIUS = 90
dist = np.linalg.norm(rgb.astype(np.float32) - np.array(TARGET_RGB, np.float32), axis=2)
mask_rgb = (dist < RGB_RADIUS).astype(np.uint8) * 255
seg_rgb = cv2.bitwise_and(rgb, rgb, mask=mask_rgb)

R, G, B = [rgb[:, :, i].astype(int) for i in range(3)]
mask_rgb_rule = (((R > 150) & (G < 100) & (B < 100)) * 255).astype(np.uint8)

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

COLOURS = {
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

h, s, v = cv2.split(hsv)
show([rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2], h, s, v],
     ["R channel", "G channel", "B channel", "Hue", "Saturation", "Value"])
