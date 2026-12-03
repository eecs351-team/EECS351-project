---
title: Methods
layout: research_page
nav_section: methods
description: "Interpretable frequency, scale, and spatial features—with explicit preprocessing and model selection."
---
<span id="methods" class="legacy-anchor" aria-hidden="true"></span>
<span id="pipeline" class="legacy-anchor" aria-hidden="true"></span>
{% include research_pipeline.html %}

## Preprocessing

Images retain their native dimensions. Pillow converts RGB to 8-bit L grayscale,
approximately $$0.299R + 0.587G + 0.114B$$, followed by float64 conversion and
division by 255. REAL and FAKE receive the same processing. There is no automatic
resizing, cropping, sharpening, or denoising in the reported feature extraction.

## Basic features: 11 energy shares

<div class="resource-grid"><section class="resource"><h3>FFT · spatial frequency</h3><p>Three shares of non-DC squared Fourier magnitude: below 0.15, from 0.15 to 0.35, and at or above 0.35 cycles/pixel.</p><a href="{{ '/pages/methods/fft.html' | relative_url }}">Fourier definition and feature equations</a></section><section class="resource"><h3>DCT · cosine basis</h3><p>Orthonormal DCT-II gives low/high AC energy shares at 0.15 cycles/pixel, plus AC energy concentration.</p><a href="{{ '/pages/methods/dct.html' | relative_url }}">Cosine definition and feature equations</a></section><section class="resource"><h3>DWT · scale and direction</h3><p>Two-level db4 with symmetric boundaries gives three directional and two scale shares of total detail energy.</p><a href="{{ '/pages/methods/dwt.html' | relative_url }}">Wavelet definition and feature equations</a></section></div>

{% include figure.html src="/docs/figures/rajuface_transforms.png" width="3250" height="1200" alt="Native 256 by 256 real and generated face examples with RGB, grayscale, FFT, DCT, and two-level wavelet representations" caption="Representations from the streaming exploratory workflow. The log displays aid visual inspection; numerical band features use squared coefficient energy. FFT/DCT band features omit DC, and wavelet features omit approximation energy." %}

## Finer frequency features (faces)

| Representation | Dimensions | Definition |
| --- | ---: | --- |
| Radial FFT | 127 | Mean power in one-cycle/image frequency rings, then log10 |
| Log-DCT blocks | 1,024 | Log10 magnitudes averaged in 8 × 8 coefficient blocks |
| Spatial grid | 32 | A 4 × 4 image grid; FFT high-energy and fine-scale DWT share per tile |
| Combined | 1,194 | Basic bands + original radial FFT + log-DCT blocks + grid |

{% include research_composition.html %}

## Hann windowing

A Fourier transform treats the image as periodic. Mismatched opposite edges
introduce discontinuities that spread energy across frequencies. A separable
two-dimensional Hann window tapers the edges, reducing boundary-related leakage
while widening spectral peaks. The implementation removes the image mean and
normalizes the window to unit mean-square power.

The mean spectra and the measured effect on Hann radial features are presented
together in [Results](../results/index.md#hann-window-comparison). Shape and level
diagnostics respectively subtract or retain the mean of each Hann log-radial vector.

## Noise residuals

A Gaussian low-pass filter retains broad image structure. Subtracting this
smoothed copy emphasizes fine variation: noise, texture, edges, image processing,
and compression artifacts. Whether those statistics complement spectral features
is an experimental question; these residuals do not isolate sensor noise.

{% include research_residual_method.html %}

$$
r = I - (g_\sigma * I), \qquad \sigma = 1\ \text{pixel}
$$

The Gaussian filter uses reflect boundaries. The 3 × 3 median residual
$$I - \mathrm{median}_{3\times3}(I)$$ also uses reflect boundaries. The finest
diagonal db4 wavelet band uses periodization; its robust MAD-based estimate is
$$\hat\sigma = \mathrm{median}(|HH_1|)/0.6745$$. This boundary rule differs from
the symmetric two-level DWT used for the original spectral band features.

| Group | Dimensions | What it measures |
| --- | ---: | --- |
| Noise level | 6 | Wavelet MAD estimate, residual spread, flat-block percentiles |
| Noise vs. brightness | 8 | Residual variance in flat 8 × 8 blocks for 8 brightness bins |
| Residual statistics | 6 | Skewness, kurtosis, and near-zero fraction of both residuals |
| Residual autocorrelation | 12 | Correlation of neighboring residual values within ±2 pixels |
| Noise level per region | 16 | Wavelet noise estimate on each tile of a 4 × 4 face grid |
| Color noise | 5 | Correlation of R, G, B residuals; chroma-to-luma noise ratios |
| All noise features | 53 | All six groups |

Noise features are standardized inside the training folds. When they are joined
to the 1,194 spectral features, PCA reduces only the spectral columns to 100
components, then concatenates them with all 53 standardized noise columns to
give 153 model inputs. Grayscale DSP and RGB-dependent color residuals remain
distinct. Definitions and synthetic checks are in the
[noise-residual report](../../docs/task4.md#features).

## Classifiers

**Feature comparison** holds the model family fixed: StandardScaler followed by
LogisticRegressionCV evaluates the feature representations. Scaling is fitted
to the entire training set **before** the estimator's internal five folds; this
pre-existing fit scope can affect CV estimates.

**Classifier comparison** evaluates Logistic Regression, linear and RBF SVM,
KNN, Gaussian Naive Bayes, and Decision Tree. A Pipeline places StandardScaler,
conditional PCA, and the model inside shuffled stratified five-fold GridSearchCV.
Preprocessing is fitted within each training fold. Inputs wider than 200 features
request 100 PCA components; among the three compared groups, this applies to combined.

Hyperparameters are selected on training data. The current test set has been
inspected during research decisions, so an untouched final holdout remains planned.
See [model equations and grids](../classification.md) and
[the model comparison](../results/index.md#classifier-comparison).

## Connection to EECS 351

| Course concept | Implemented work and scope |
| --- | --- |
| Basis representations and frequency | FFT, DCT, DWT, energy ratios, and Hann windowing |
| Linear filtering | Synthetic 25-tap FIR low-pass and high-pass residual; Gaussian low-pass noise residuals on the face images |
| Sampling and aliasing | Synthetic twofold decimation with and without prefiltering |
| Out-of-class techniques | Logistic Regression and five additional classifiers |

The [filtering and sampling demonstration](filtering-sampling.md) uses a synthetic
signal. The noise-residual study applies low-pass filtering to the face images;
a resizing study on the face data remains planned.
Course coverage has not been formally confirmed by the instructor.

<details markdown="block"><summary>Implementation contracts and detailed derivations</summary>

- [FFT equations](fft.md), [DCT equations](dct.md), [DWT equations](dwt.md).
- [Full feature definitions and extraction details](../../docs/task2.md#features).
- [Classifier pipelines and hyperparameter grids](../../docs/task3.md).
- [Noise-residual definitions, results, and limitations](../../docs/task4.md).
- [Software architecture](../../docs/architecture.md).

</details>
