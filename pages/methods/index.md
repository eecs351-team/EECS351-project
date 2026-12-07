---
title: Methods
layout: research_page
nav_section: methods
description: "Measure spectral structure, multiscale residual variation, and use a disjoint holdout to evaluate an OOF RBF-SVM stack."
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

Broader bands discard spectral shape. The published combined representation keeps
radial frequency detail, local cosine structure, and spatial variation:

{% include research_composition.html %}

The improved follow-up adds 63 angular, quadrant, and radial-shape descriptors.
Together with the original 1,194 columns, the richer spectral branch contains
1,257 values before PCA. [Complete feature definitions](../../docs/task2.md#features)
and the [fusion improvement guide](../../docs/experiments/fusion_improvement.md)
specify thresholds, normalization, ordering, and extraction details.

## Hann windowing

A Fourier transform treats the image as periodic. A separable 2D Hann window
tapers mismatched edges, reducing boundary leakage while widening spectral peaks.
The implementation removes the mean and normalizes window power. Hann radial
features are a separate representation; the combined spectral vector retains
the original **unwindowed** radial spectrum.

[Inspect the measured comparison](../results/index.md#hann-window-comparison).

## Noise and multiscale residuals

Subtracting a Gaussian-smoothed image emphasizes fine variation:

$$
r = I - (g_\sigma * I), \qquad \sigma = 1\ \text{pixel}
$$

The residual contains noise, texture, edges, and processing/compression artifacts;
it does not isolate sensor noise. Gaussian and 3 × 3 median filters use reflect
boundaries. The finest diagonal db4 band uses periodization and a robust
MAD-based level estimate, distinct from the symmetric two-level spectral DWT.

The original 53 descriptors summarize level, brightness dependence, distribution
shape, autocorrelation, spatial variation, and RGB relationships. The improved
follow-up adds 56 multiscale descriptors from Gaussian smoothers at
`sigma = 0.5, 1.0, 1.5, 2.0`, median filters at `3×3` and `5×5`, two-level DWT
detail, scale ratios, skewness, kurtosis, autocorrelation, and near-zero fractions.
The enhanced residual branch therefore contains 109 values.
[Residual equations and all six original feature groups](../../docs/task4.md#features)
remain in the technical report.

## Improved spectral–residual fusion

{% include research_pipeline.html %}

The spectral branch is standardized and reduced with PCA; the residual branch is
standardized and passed through. Spectral-only, noise-only, and rich-feature RBF
SVMs generate out-of-fold decision scores on the training data. A logistic
meta-model combines those scores. All preprocessing, hyperparameters, PCA, block
weights, and stacking settings are selected inside training CV only.

## Evaluation protocol

The original reference experiment uses {{ site.data.research.totals_display.train }}
training images and {{ site.data.research.totals_display.test }} test images. The
improved follow-up keeps that training set, retains the reference set for direct
historical comparison, and adds {{ site.data.fusion_improvement.counts_display.holdout }}
records from unused test-shard positions. These holdout records are disjoint from
the reference subset. They are fixed before model selection and are not used to
choose features, PCA, C, gamma, block weights, or stack settings.

## Classifiers

The experiments use different training procedures; their historical progression
is not a controlled single-variable ablation.

| Study | Preprocessing and selection |
| --- | --- |
| Feature representations | StandardScaler fits the full training set before LogisticRegressionCV's internal five folds; no PCA. This fit scope can affect CV estimates. |
| Six-classifier comparison | StandardScaler, conditional PCA, and classifier fit inside shuffled stratified five-fold GridSearchCV. Sets wider than 200 columns request 100 PCA components. |
| Reference residuals and fusion | The same fold-fitted search; noise-only uses scaling, while fusion applies PCA only to spectral columns. |
| Improved fusion | Block-aware C/gamma/weight search, PCA-dimension and whitening sweeps, richer spectral/residual features, and OOF stacking. |

The evaluated models include Logistic Regression, linear/RBF SVMs, KNN, Gaussian
Naive Bayes, Decision Tree, and the final stacked RBF-SVM ensemble.
[Model definitions and grids](../classification.md).

<span id="connection-to-eecs-351" class="legacy-anchor" aria-hidden="true"></span>
The [filtering and sampling demonstration](filtering-sampling.md) connects FIR
filtering and aliasing to the course. Face resizing robustness remains future work.