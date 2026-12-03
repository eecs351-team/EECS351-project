---
title: Methods
layout: research_page
nav_section: methods
description: "Measure spectral structure and residual variation, then evaluate their predictive value."
---
<span id="methods" class="legacy-anchor" aria-hidden="true"></span>
<span id="pipeline" class="legacy-anchor" aria-hidden="true"></span>

## Preprocessing

Images retain native resolution. Spectral extraction uses Pillow L grayscale,
approximately $$0.299R + 0.587G + 0.114B$$, converted to float64 in [0, 1].
Residual extraction also retains RGB for channel statistics. Both classes receive
the same processing, with no automatic resizing, cropping, or sharpening.

## Basic features: 11 energy shares

<div class="resource-grid"><section class="resource"><h3>FFT · frequency</h3><p>Three non-DC energy shares describe low, middle, and high spatial frequencies.</p><a href="{{ '/pages/methods/fft.html' | relative_url }}">Fourier equations</a></section><section class="resource"><h3>DCT · cosine basis</h3><p>Low/high AC shares and concentration describe cosine-coefficient energy.</p><a href="{{ '/pages/methods/dct.html' | relative_url }}">Cosine equations</a></section><section class="resource"><h3>DWT · scale &amp; direction</h3><p>Two-level db4 separates directional and fine/coarse detail energy.</p><a href="{{ '/pages/methods/dwt.html' | relative_url }}">Wavelet equations</a></section></div>

{% include figure.html src="/docs/figures/rajuface_transforms.png" scroll=true alt="A real and a generated face with grayscale, Fourier, cosine, and wavelet representations" caption="Native-resolution streaming examples. Log displays aid inspection; numerical features use squared coefficient energy." %}

## Finer frequency features (faces)

Broader bands discard spectral shape. The combined representation retains radial
frequency detail, local cosine structure, and spatial variation:

{% include research_composition.html %}

[Complete feature definitions](../../docs/task2.md#features) specify thresholds,
normalization, ordering, and extraction details.

## Hann windowing

A Fourier transform treats the image as periodic. A separable 2D Hann window
tapers mismatched edges, reducing boundary leakage while widening spectral peaks.
The implementation removes the mean and normalizes window power. Hann radial
features are a separate representation; the combined spectral vector retains
the original **unwindowed** radial spectrum.

[Inspect the measured comparison](../results/index.md#hann-window-comparison).

## Noise residuals

Subtracting a Gaussian-smoothed image emphasizes fine variation:

$$
r = I - (g_\sigma * I), \qquad \sigma = 1\ \text{pixel}
$$

The residual contains noise, texture, edges, and processing/compression artifacts;
it does not isolate sensor noise. Gaussian and 3 × 3 median filters use reflect
boundaries. The finest diagonal db4 band uses periodization and a robust
MAD-based level estimate, distinct from the symmetric two-level spectral DWT.

The 53 descriptors summarize level, brightness dependence, distribution shape,
autocorrelation, spatial variation, and RGB relationships.
[Residual equations and all six feature groups](../../docs/task4.md#features)
remain in the technical report.

## Spectral–noise fusion

{% include research_pipeline.html %}

## Classifiers

The experiments use different training procedures; their progression is not a
controlled single-variable ablation.

| Study | Preprocessing and selection |
| --- | --- |
| Feature representations | StandardScaler fits the full training set before LogisticRegressionCV's internal five folds; no PCA. This fit scope can affect CV estimates. |
| Six-classifier comparison | StandardScaler, conditional PCA, and classifier fit inside shuffled stratified five-fold GridSearchCV. Sets wider than 200 columns request 100 PCA components. |
| Residuals and fusion | The same fold-fitted search; noise-only uses scaling, while fusion applies PCA only to spectral columns. |

The six models are Logistic Regression, linear/RBF SVM, KNN, Gaussian Naive Bayes,
and Decision Tree. Hyperparameters use training data. The repeatedly inspected
test set is not an untouched final validation set.
[Model definitions and grids](../classification.md).

<span id="connection-to-eecs-351" class="legacy-anchor" aria-hidden="true"></span>
The [filtering and sampling demonstration](filtering-sampling.md) connects FIR
filtering and aliasing to the course. Face resizing robustness remains future work.
