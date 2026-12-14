---
title: Methods
layout: research_page
nav_section: methods
description: "From two complementary DSP feature branches to three RBF SVMs and an out-of-fold stacking model."
---
<span id="methods" class="legacy-anchor" aria-hidden="true"></span>
<span id="pipeline" class="legacy-anchor" aria-hidden="true"></span>
{% assign improvement = site.data.fusion_improvement %}

## Overall methodology

Can interpretable signal measurements distinguish photographed from generated
faces? We measure **frequency structure** and **fine spatial variation** in parallel,
refine what each representation retains, and combine complementary predictions.

{% include research_method_overview.html %}

## Course tools and beyond-course tools
{: #course-tools }

The detector applies three course tools: change of basis, frequency-domain
analysis, and linear filtering. A separate sampling experiment demonstrates a
fourth course topic. The machine-learning methods go beyond these DSP topics.

<div class="table-scroll" tabindex="0" role="region" aria-label="Course and beyond-course tools with implementation and evidence" markdown="block">

| Tool | What we did | Implementation and output |
| --- | --- | --- |
| **Course: processing signals in a different basis** | Express image content in Fourier, cosine, and wavelet coefficients, including orientation and scale. | `src/features/transforms.py`; [FFT](fft.md), [DCT](dct.md), [DWT](dwt.md), [transform examples](../results/rajuface.md). |
| **Course: frequency-domain analysis** | Remove DC from energy ratios, retain radial power and directional structure, and test a Hann window to reduce boundary leakage. | `src/features/band_features.py`, `spectral.py`; [spectral comparisons](../results/index.md#dsp-feature-comparison). |
| **Course: linear filtering and convolution** | Subtract Gaussian-smoothed images to measure fine variation; design a 25-tap Hamming-windowed FIR filter and inspect its frequency response. | `src/features/noise.py`, `src/visualization/sampling.py`; [residual results](../results/index.md#noise-residual-features), [FIR demonstration](filtering-sampling.md). |
| **Course: sampling, Nyquist frequency, and aliasing** | Decimate a synthetic two-frequency image by 2, comparing outputs with and without low-pass prefiltering. | `src/visualization/sampling.py`; [sampling setup and figure](filtering-sampling.md). This is separate from face-classifier evaluation. |
| **Beyond course: RBF SVM, PCA, and OOF stacking** | Learn nonlinear boundaries, reduce spectral dimension inside folds, and learn a logistic combination of three model scores. | `src/models/`, `src/experiments/fusion_improvement.py`; [classifier comparison](../classification.md), [final evaluation](../results/index.md#final-model-evaluation). |

</div>

## Image preprocessing

<span id="preprocessing" class="legacy-anchor" aria-hidden="true"></span>
The main study uses the **140k Real and Fake Faces** dataset: FFHQ photographs
(REAL) and StyleGAN faces (FAKE), stored as native **256 × 256 JPEGs**.
Both classes receive identical preprocessing: Pillow's 8-bit L grayscale is scaled
to float64 in [0, 1] for spectral extraction; matching normalized RGB is retained
for color-dependent residual features. Images keep their native resolution.
[Dataset provenance and splits](../datasets.md).

## Two complementary feature branches

Spectral descriptors summarize how detail is distributed across frequency,
direction, and location. Residual descriptors summarize the fine variation left
after smoothing, including its scale, spatial correlation, and color relationships.

{% include research_feature_branches.html %}

<details class="data-details" markdown="block"><summary>See the transforms and spatial residuals</summary>

{% include figure.html src="/docs/figures/rajuface_transforms.png" scroll=true alt="A real and a generated face with grayscale, Fourier, cosine, and wavelet representations" caption="Native-resolution streaming examples illustrate the spectral branch. Log displays aid inspection; basic energy features use squared coefficients." %}

{% include figure.html src="/docs/figures/noise/noise_examples.png" alt="A real and generated face with Gaussian residuals and magnified crops showing hair, edges, and fine texture" caption="The spatial branch subtracts broad structure. Visible edges and texture explain why residuals cannot be interpreted as pure sensor noise." %}

</details>

<span id="hann-windowing" class="legacy-anchor" aria-hidden="true"></span>
**Separate diagnostic: Hann windowing.** A Fourier transform treats image edges as
periodic. A 2D Hann taper reduces boundary leakage while widening spectral peaks;
the implementation removes the mean and normalizes window power. The original
combined 1,194-feature vector uses **unwindowed radial FFT**, as do the added
directional descriptors. [Inspect the Hann comparison](../results/index.md#hann-window-comparison).

## Classification architecture

<span id="improved-spectralresidual-fusion" class="legacy-anchor" aria-hidden="true"></span>
The original fusion experiment concatenates spectral PCA components and residual
features for one classifier. The final architecture keeps **three parallel RBF
SVM base learners**, each with its own inputs and preprocessing:

{% include research_stacking.html %}

For each training image, out-of-fold (OOF) scores come from base learners fitted
on the other folds. The meta-model learns from these three scores per image.
For evaluation, each base learner is refitted on all training images; their new
decision scores pass through the fitted meta-model to predict REAL / FAKE.
[How this architecture performs](../results/index.md#final-model-evaluation).

## Training and evaluation protocol

<span id="evaluation-protocol" class="legacy-anchor" aria-hidden="true"></span>
<dl class="protocol-splits">
  <div><dt>{{ improvement.counts_display.train }} training images</dt><dd>Balanced by class. Feature, PCA, hyperparameter, block-weight, and model choices use training cross-validation only.</dd></div>
  <div><dt>{{ improvement.counts_display.reference }} reference images</dt><dd>Previously inspected during earlier research; retained for historical comparison.</dd></div>
  <div><dt>{{ improvement.counts_display.holdout }} disjoint-holdout images</dt><dd>Balanced, fixed unused records in the same test shard, with no overlap with the reference subset. Excluded from every selection step.</dd></div>
</dl>

The holdout measures performance on new records from the **same face dataset and
generator family**. Cross-generator and cross-dataset validation remain open.
[Results and limitations](../results/index.md#limitations).

<span id="classifiers" class="legacy-anchor" aria-hidden="true"></span>
<details class="data-details" markdown="block"><summary>Why the historical experiments use different training procedures</summary>

| Study | Preprocessing and selection |
| --- | --- |
| Spectral feature representations | StandardScaler fits the full training matrix before LogisticRegressionCV's internal five folds; no PCA. This fit scope can affect CV estimates. |
| Six-classifier comparison | StandardScaler, conditional PCA, and classifier fit inside shuffled stratified five-fold GridSearchCV. Combined spectral features use 100 PCA inputs. |
| Original residuals and fusion | Fold-fitted searches; noise-only uses scaling, while fusion applies PCA only to spectral columns. |
| Improved fusion and stacking | Training-only stratified five-fold CV, block-aware searches, PCA/weight sweeps, rich descriptors, and OOF scores. The published run uses one repeat. |

These studies form a research progression, **not a controlled single-variable
ablation**. Meta-CV on the OOF score matrix is an approximate estimate; the
reported holdout scores come from the fully refitted base learners.
[Classifier definitions and search grids](../classification.md).

</details>

## Technical details

Transform equations remain in the [FFT](fft.md), [DCT](dct.md), and [DWT](dwt.md)
guides. The [spectral report](../../docs/task2.md#features) specifies frequency
bins and coefficient blocks; the [residual report](../../docs/task4.md#features)
specifies filters, boundary conventions, and all six original descriptor groups.
The [fusion improvement guide](../../docs/experiments/fusion_improvement.md)
documents refined features, model selection, and reproducible commands.

<span id="connection-to-eecs-351" class="legacy-anchor" aria-hidden="true"></span>
[Filtering and sampling](filtering-sampling.md) separately demonstrates FIR
prefiltering and aliasing. [CIFAKE](../results/cifake.md) remains an initial DSP
exploration at 32 × 32; it is separate from the face-classification evaluation.
