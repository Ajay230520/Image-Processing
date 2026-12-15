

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
EPS = 1e-6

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
imgpath = image_path("hacker_dog.webp")
clean = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE).astype(np.float64) / 255.0

print("Treating Gaussian noise:-")
g = gaussian_noise(clean)
outs = [arithmetic_mean(g), geometric_mean(g), harmonic_mean(g)]
names = ["Arithmetic", "Geometric", "Harmonic"]
show([clean, g] + outs,
     ["Original", f"Gaussian noise  PSNR={psnr(clean, g):.1f} dB"] +
     [f"{n}  PSNR={psnr(clean, o):.1f} dB" for n, o in zip(names, outs)], cols=5)

print("\nTreating Salt noise:-")
s = salt_noise(clean)
h_s = harmonic_mean(s)
c_neg = contraharmonic_mean(s, Q=-1.5)
c_pos_wrong = contraharmonic_mean(s, Q=1.5)
show([s, arithmetic_mean(s), h_s, c_neg, c_pos_wrong],
     ["Salt noise", "Arithmetic", "Harmonic", "Contra-harmonic Q=-1.5 (good)",
      "Contra-harmonic Q=+1.5 (wrong sign)"], cols=5)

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
