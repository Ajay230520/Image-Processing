# Image Processing Practicals — Objectives and Theory

**Programme:** M.Tech Software Engineering  
**Institute:** L. D. College of Engineering, Ahmedabad  
**Subject:** Image Processing (ME01000681)  
**Term:** 2026–27

## Practical 1 — Sampling and Quantization

**Objectives**
- Understand spatial sampling and gray-level quantization.
- Observe the effect of reduced image dimensions and bit depth.

**Theory**
A digital image is a two-dimensional discrete matrix of pixels. Sampling converts spatial coordinates into a pixel grid; keeping every k-th row and column reduces spatial resolution and can remove fine detail or cause aliasing. Quantization maps intensities to a finite set of levels. With b bits per pixel, L = 2^b gray levels are available. Fewer levels increase quantization error and may create false contouring. Sampling controls spatial resolution; quantization controls intensity resolution.

---

## Practical 2 — Image Enhancement

**Objectives**
- Apply brightness, threshold, negative, logarithmic and power-law transforms.
- Compare the visual effects of point-processing operations.

**Theory**
A point transformation changes each pixel independently using s = T(r), where r is input intensity and s is output intensity. For an 8-bit image, values are clipped to 0–255. Brightness adjustment adds or subtracts a constant. Thresholding produces a binary image; the negative s = 255 − r reverses intensities. The log transform s = c log(1+r) expands dark values, while the power-law transform s = 255(r/255)^gamma brightens for gamma < 1 and darkens for gamma > 1.

---

## Practical 3 — Histogram Processing

**Objectives**
- Calculate and interpret image histograms.
- Apply contrast stretching, histogram equalization, CLAHE and histogram matching.

**Theory**
A gray-level histogram h(rk) counts pixels at intensity rk; its normalized form estimates intensity probabilities. Contrast stretching linearly expands a selected intensity interval. Histogram equalization uses the cumulative distribution function (CDF) to redistribute global intensity values. CLAHE performs equalization in local tiles and clips histogram peaks to limit noise amplification. Histogram matching maps the input distribution toward a reference image distribution.

---

## Practical 4 — Spatial Filters

**Objectives**
- Implement smoothing and sharpening filters.
- Apply median, maximum and minimum order-statistics filters.

**Theory**
Spatial filters compute each output pixel from a local neighbourhood. Linear filters use a kernel to form a weighted sum. Mean and Gaussian masks smooth images by suppressing high-frequency variations, but can blur edges. The Laplacian emphasizes rapid intensity changes; high-boost filtering adds a scaled high-frequency component to the original image. Median, maximum and minimum filters are nonlinear order-statistics operations. Median filtering is effective against salt-and-pepper noise while generally preserving edges better than averaging.

---

## Practical 5 — Frequency-Domain Filters

**Objectives**
- Compute the 2-D DFT and visualize the frequency spectrum.
- Demonstrate ideal, Butterworth and Gaussian low-pass and high-pass filters.

**Theory**
The 2-D DFT represents an image in spatial-frequency components. Low frequencies correspond to slowly varying regions; high frequencies represent edges and fine detail. Frequency filtering multiplies the centred transform F(u,v) by a transfer function H(u,v), followed by the inverse DFT. Low-pass filters retain low frequencies and smooth the image. High-pass filters retain detail and can be formed as H_HP = 1 - H_LP. Ideal cutoffs may produce ringing; Butterworth and Gaussian filters have smoother transitions.

---

## Practical 6 — Noise Removal Using Mean Filters

**Objectives**
- Restore images degraded by Gaussian, salt and pepper noise.
- Implement four mean filters and compare results using PSNR.

**Theory**
Mean filters estimate a pixel from its m x n neighbourhood. The arithmetic mean averages all values; the geometric mean uses their product; the harmonic mean averages reciprocals and is useful for salt noise but poor for pepper noise. The contra-harmonic mean is fhat = sum(g^(Q+1)) / sum(g^Q). Positive Q is used to reduce pepper noise and negative Q to reduce salt noise. PSNR is derived from mean squared error; a higher value generally indicates better reconstruction.

---

## Practical 7 — Geometric Transformations

**Objectives**
- Perform translation, scaling, rotation, shrinking and zooming.
- Use affine matrices and compare interpolation results.

**Theory**
Geometric transformations change pixel coordinates. Translation shifts an image; scaling changes size; rotation changes orientation. Homogeneous-coordinate matrices represent these affine operations and allow them to be combined. Inverse mapping calculates the source coordinate for every output pixel, avoiding holes that can occur with forward mapping. Non-integer source coordinates require interpolation: nearest-neighbour selects the closest pixel, while bilinear interpolation uses a weighted average of four neighbours.

---

## Practical 8 — Wavelet Transform

**Objectives**
- Perform a 2-D Haar wavelet decomposition.
- Visualize sub-bands, reconstruct the image and inspect coefficient compression.

**Theory**
The 2-D DWT applies low-pass and high-pass filtering along rows and columns to produce LL (approximation), LH and HL (directional detail), and HH (diagonal detail) sub-bands. Repeating the transform on LL creates a multiresolution pyramid. The Haar wavelet combines neighbouring samples into averages and differences. The inverse transform reconstructs the original image when all coefficients are retained; thresholding small detail coefficients demonstrates lossy compression.

---

## Practical 9 — DCT Image Compression

**Objectives**
- Implement 8x8 block DCT and JPEG-style quantization.
- Compare reconstructed quality and approximate compression at different quality factors.

**Theory**
The DCT represents an image block as a weighted sum of cosine basis functions. The DC coefficient represents average intensity; other coefficients represent spatial frequencies. JPEG-style compression level-shifts the image, divides it into 8x8 blocks, applies the DCT and quantizes coefficients using a quantization table. The inverse process dequantizes and applies the inverse DCT. Stronger quantization generally improves compression but reduces image quality; PSNR measures reconstruction fidelity.

---

## Practical 10 — Morphological Operations

**Objectives**
- Apply erosion, dilation, opening, closing and boundary extraction.
- Understand the effect of a structuring element on binary shapes.

**Theory**
Morphological processing modifies binary shapes using a structuring element that defines the local neighbourhood. Erosion removes boundary pixels and shrinks foreground objects; dilation adds boundary pixels and expands them. Opening is erosion followed by dilation and can remove small foreground noise. Closing is dilation followed by erosion and can fill small holes or gaps. Boundary extraction subtracts the eroded image from the original.

---

## Practical 11 — Image Segmentation

**Objectives**
- Apply global and adaptive thresholding.
- Detect edges and segment colour regions in RGB and HSV.

**Theory**
Segmentation divides an image into meaningful regions. Thresholding classifies pixels by intensity; Otsu's method selects a global threshold by maximizing between-class variance, while adaptive thresholding uses local neighbourhoods. Edge-based methods identify strong intensity gradients; Sobel estimates horizontal and vertical derivatives, while Canny combines smoothing, non-maximum suppression and hysteresis. Colour segmentation selects pixels by RGB distance or by HSV ranges; HSV separates hue from brightness and can be more robust to illumination changes.

## Practical code and execution

The complete source code and generated outputs are maintained in the individual practical notebooks and Python scripts in this repository. Use the practical README index to open each notebook in GitHub or Google Colab.
