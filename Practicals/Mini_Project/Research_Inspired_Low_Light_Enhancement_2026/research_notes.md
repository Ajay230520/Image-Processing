# 2026 Literature Study Notes: Low-Light Image Enhancement

**Literature cut-off:** 16 December 2026. The notes below distinguish each paper's reported method from the simplified implementation in this repository.

## 1. Zheng et al. (January 2026) — review paper

**Title:** “A comprehensive review of low-light image enhancement methods.”  
**Journal:** *Signal Processing: Image Communication*, Volume 140, Article 117435.  
**DOI:** https://doi.org/10.1016/j.image.2025.117435  
**Publisher page:** https://www.sciencedirect.com/science/article/abs/pii/S092359652500181X

### What it studies
The review covers traditional histogram methods, Retinex and variational approaches, deep-learning methods, datasets and evaluation metrics. It distinguishes uniformly dark scenes from non-uniform illumination such as backlit or partially shadowed scenes.

### Useful lesson
A method should not be judged only by brightness. Noise, edge/detail loss, colour distortion, generalization and computational speed matter. The review also emphasizes that dataset choice and metric suitability affect comparisons.

### How this project uses it
We compare more than one enhancement baseline and report luminance, contrast, entropy, edge strength and colourfulness. These descriptive statistics are not substitutes for human assessment or paired-reference metrics.

---

## 2. Maheswari & Jagatheswari (3 August 2026) — fuzzy + CLAHE

**Title:** “Enhancing low contrast color images via pythagorean interval-valued fuzzy sets and CLAHE.”  
**Journal:** *PLOS ONE*, 21(8), e0354362.  
**DOI:** https://doi.org/10.1371/journal.pone.0354362  
**Open-access article:** https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0354362  
**Direct PDF:** https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0354362&type=manuscript

### What it studies
The authors propose a Pythagorean fuzzy image construction using a parameterized nonlinear membership mapping, followed by CLAHE. They motivate this by the need to handle uncertainty in dark regions while improving local contrast and colour fidelity. Their evaluation includes entropy, absolute mean brightness error, contrast improvement index, correlation, SSIM and NIQE.

### Useful lesson
CLAHE alone can produce excessive contrast, brightness shifts or colour changes. A preceding intensity-modeling stage may help regulate the input to local contrast enhancement.

### How this project uses it
We include a simple nonlinear, fuzzy-inspired luminance mapping before CLAHE. This is an educational approximation only. It does **not** implement the paper's interval-valued Pythagorean membership/non-membership construction or claim to reproduce its results.

---

## 3. Xu et al. (March 2026) — adaptive gamma + detail refinement

**Title:** “Towards fast and effective low-light image enhancement via adaptive Gamma correction and detail refinement.”  
**Journal:** *Journal of Visual Communication and Image Representation*, Volume 116, Article 104724.  
**DOI:** https://doi.org/10.1016/j.jvcir.2026.104724  
**Publisher page:** https://www.sciencedirect.com/science/article/pii/S1047320326000192

### What it studies
The paper describes a lightweight low-light enhancement framework with an adaptive gamma map and a nonlinear refinement module intended to preserve details while adapting to non-uniform illumination. The publisher highlights a model with approximately 8k parameters.

### Useful lesson
Brightness correction and detail refinement should be considered together. A global brightness lift can make details more visible but can also create artifacts or fail in spatially varying lighting.

### How this project uses it
We estimate a simple gamma value from mean luminance and apply a mild edge/detail refinement after CLAHE. This is not the paper's learned adaptive gamma map or its trained refinement network.

---

## 4. Cao & Wang (4 December 2026) — deep-learning enhancement

**Title:** “A low-light image enhancement method based on deep learning.”  
**Journal:** *PLOS ONE*, 21(12), e0363662.  
**DOI:** https://doi.org/10.1371/journal.pone.0363662  
**Open-access article:** https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0363662  
**Direct PDF:** https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0363662&type=manuscript

### What it studies
The authors describe an encoder-decoder framework with CBAM attention for denoising, Laplacian-pyramid detail compensation, and illumination/reflection correction modules. The abstract reports comparisons with RetinexNet, RetinexFormer and Zero-DCE, and evaluation on LOL-v2 and MIT-Adobe FiveK.

### Useful lesson
Noise suppression, structural detail recovery and natural-looking output are important in addition to brightness. Deep learning can help, but it introduces training-data, compute and generalization requirements.

### How this project uses it
The mini-project uses a CPU-friendly bilateral smoothing and unsharp-mask refinement as a classical demonstration of the detail-preservation concern. It does not implement CBAM, an encoder-decoder, Laplacian-pyramid compensation or the paper's trained model.

---

## Research gap and mini-project scope

The 2026 literature repeatedly identifies a balance between brightness, local contrast, colour consistency, noise and fine details. A small practical can explore this balance without pretending to reproduce a deep neural network.

**Project title:** Research-Inspired Adaptive Low-Light Image Enhancement using Fuzzy Mapping, CLAHE and Detail Refinement.

**Implemented pipeline:** LAB luminance extraction → adaptive gamma estimate → simplified fuzzy-inspired nonlinear mapping → CLAHE → mild denoising/detail refinement → colour reconstruction.

**Baselines:** Adaptive gamma only; CLAHE only; proposed combined pipeline.

**Evaluation:** Visual comparison and no-reference descriptive measures (mean luminance, standard deviation, entropy, edge strength and colourfulness). PSNR/SSIM are computed only if a paired well-exposed reference image is provided.

**Research integrity:** Do not compare our small implementation's values directly with the published papers' reported values unless the same datasets, preprocessing, metrics and evaluation protocol have been reproduced.
