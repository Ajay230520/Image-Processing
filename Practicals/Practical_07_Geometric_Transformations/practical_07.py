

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

imgpath = image_path("man_glasses.webp")
img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
h, w = img.shape

print("Translation:-")
show([img, translate(img, 80, 40), translate(img, -60, -100)],
     ["Original", "Translate (+80, +40)", "Translate (-60, -100)"])

print("\nScaling:-")
show([img, scale(img, 1.5, 1.5), scale(img, 0.5, 1.0), scale(img, 1.0, 1.5)],
     [f"Original {w}x{h}", "Scale 1.5x, 1.5x", "Scale 0.5x (x), 1x (y)", "Scale 1x (x), 1.5x (y)"],
     cols=4)

print("\nRotation:-")
show([img, rotate(img, 30), rotate(img, 90), rotate(img, -45, expand=True)],
     ["Original", "Rotate 30 deg (cropped)", "Rotate 90 deg", "Rotate -45 deg (canvas expanded)"],
     cols=4)

print("\nShrinking:-")
small_area = shrink(img, 4, cv2.INTER_AREA)
small_near = shrink(img, 4, cv2.INTER_NEAREST)
show([small_area, small_near, shrink(img, 2)],
     [f"Shrink 4x (INTER_AREA) {small_area.shape[1]}x{small_area.shape[0]}",
      "Shrink 4x (nearest)", "Shrink 2x"])

print("\nZooming:-")
show([zoom(img, 3, cv2.INTER_NEAREST), zoom(img, 3, cv2.INTER_LINEAR), zoom(img, 3, cv2.INTER_CUBIC)],
     ["Zoom 3x - nearest neighbour", "Zoom 3x - bilinear", "Zoom 3x - bicubic"])

print("\nMixed:-")
M = cv2.getRotationMatrix2D((w / 2, h / 2), 20, 0.8)
M[:, 2] += (40, 30)
combined = cv2.warpAffine(img, M, (w, h))
show([img, combined], ["Original", "Rotate 20 deg + scale 0.8 + translate (40, 30)"], cols=2)
