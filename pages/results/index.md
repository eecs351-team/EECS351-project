---
title: Results
layout: research_page
nav_section: results
research_charts: true
description: "From observed spectral structure to measured classification performance. All numerical comparisons use the published experiment records."
---
<span id="main-findings-so-far" class="legacy-anchor" aria-hidden="true"></span>
<span id="results-and-discussion" class="legacy-anchor" aria-hidden="true"></span>
<span id="why-accuracy-is-limited" class="legacy-anchor" aria-hidden="true"></span>
{% assign research = site.data.research %}
<div class="note-panel"><p><strong>Scope of these results.</strong> {{ research.totals.train }} balanced training images and {{ research.totals.test }} test images from separate face dataset shards, seed {{ research.seed }}. REAL = 0; FAKE = 1. The current test set has informed research decisions; these scores are not a final untouched-holdout or cross-generator evaluation.</p></div>

<nav aria-label="Results sections"><ul class="link-list"><li><a href="#frequency-domain-observations">Frequency observations</a></li><li><a href="#dsp-feature-comparison">Feature comparison</a></li><li><a href="#classifier-comparison">Classifier comparison</a></li><li><a href="#noise-residual-features">Noise residuals</a></li><li><a href="#spectralnoise-fusion">Fusion</a></li><li><a href="#statistical-uncertainty-and-paired-comparisons">Uncertainty</a></li><li><a href="#limitations">Limitations</a></li></ul></nav>

## Frequency-domain observations

Class-average spectra are broadly similar. The stored figures do not show an
obvious universal grid-like fingerprint; their differences require numerical
description. Generated faces have lower fine-detail energy on average in these
training summaries. This observation does not establish a causal explanation.

## Hann window comparison

{% include research_compare.html %}

The window reduces edge-related frequency-axis structure. In the separate radial
feature experiment, it also improves the stored test accuracy. That change is
measured below; it does not mean that every feature group uses Hann preprocessing.

## Radial spectrum analysis

{% include figure.html src="/docs/figures/faces/radial_spectrum.png" width="2400" height="800" alt="Real and fake class-average radial Fourier spectra over image frequency" caption="Radial summaries retain the frequency profile that three broad energy bands discard. Training-class means describe the dataset; held-out classification assesses whether the representation is useful." %}

The CSV includes **Hann shape-only** and **Hann level-only** diagnostics. Shape
subtracts the per-image mean log power; level retains that one mean. Both are
included in the full feature chart and downloadable metrics, keeping this
diagnostic evidence visible.

## Spatial grid analysis

{% include figure.html src="/docs/figures/faces/grid_effects.png" width="2600" height="880" alt="Class differences in FFT high-frequency and wavelet fine-scale features across a four by four face grid" caption="Frequency differences vary across aligned face regions. Eye and central-face regions show stronger differences in these training summaries; alignment and image content remain potential influences." %}

## DSP feature comparison

The model family is held fixed as Logistic Regression. StandardScaler fits the
whole training matrix before LogisticRegressionCV's internal five folds. The
chart includes every published feature group, including JPEG and shape/level controls.

{% include research_feature_chart.html %}

The basic bands provide limited separation. Finer spectral structure performs
better in the stored experiment, with combined features the strongest feature
configuration. A JPEG table-only control is at chance; this is a limited control
for the measured compression cue, rather than evidence of general robustness.

## Classifier comparison

Select a feature set and metric. Each configuration uses training-only five-fold
hyperparameter search. StandardScaler and conditional PCA are fitted within
training folds. Combined features are reduced from 1,194 dimensions to 100;
basic and Hann radial remain at 11 and 127 dimensions.

{% include research_classifier_chart.html %}

<p class="small">Accuracy and AUC show their 0.50 chance reference. F1, precision, and recall have no universal 0.50 chance baseline. The full 0–1 scale is retained for every selection.</p>

## Noise-residual features

A Gaussian low-pass filter (σ = 1 pixel) estimates each face's smooth structure;
the **residual** emphasizes fine variation, including texture, edges, noise, and
processing or compression artifacts. Fifty-three classical descriptors of
that residual (wavelet MAD noise level, noise versus brightness, residual
statistics and autocorrelation, per-region noise, and color-channel noise) are
evaluated alone and joined to the 1,194 combined spectral features. The same
images and fold-fitted model selection as the classifier comparison are used;
for spectral + noise, PCA reduces only the spectral columns. See
[Methods](../methods/index.md#noise-residuals) for definitions.

The individual groups provide limited separation with Logistic Regression;
all 53 descriptors together reach
{{ site.data.research.noise_best.accuracy_display }} with an RBF SVM, comparable
to the 1,194 spectral features. Adding them to the spectral features improves both
Logistic Regression and the RBF SVM on the same test images; the two feature sets
make different mistakes. These are comparisons on the current, already-inspected
test set, not a final holdout result.

{% include figure.html src="/docs/figures/noise/noise_examples.png" width="2200" height="1480" alt="A real and a generated face in grayscale, their Gaussian high-pass residuals, and a zoomed crop of each residual" caption="Residual I − Gaussian(I). Edges, hair, and fine texture remain visible; this is not a pure sensor-noise measurement." %}

{% include figure.html src="/docs/figures/noise/noise_effects.png" width="3200" height="1600" alt="Bar chart of Cohen's d for each scalar noise feature and a four by four map of per-region noise-level effects" caption="Stored training-set effect sizes summarize class differences in residual spread, channel correlation, and spatial variation. They describe this dataset and do not isolate a causal generator or sensor mechanism." %}

{% include figure.html src="/docs/figures/noise/noise_level.png" width="2400" height="840" alt="Residual variance versus brightness for real and generated faces, and histograms of the global wavelet noise estimate" caption="Real faces have more residual variance at mid brightness, mostly skin. Both curves fall with brightness, unlike raw sensor shot noise: after the dataset's resizing and JPEG compression these are noise-residual statistics, not a direct sensor-noise measurement." %}

{% include figure.html src="/docs/figures/noise/noise_acf.png" alt="Class-average spatial autocorrelation of Gaussian residuals and real-minus-fake differences at neighboring pixel lags" caption="Residuals are spatially correlated. Class-average lag patterns quantify differences beyond a single noise-level estimate; they do not imply white sensor noise." %}

## Spectral–noise fusion

The grouped comparison holds the test images fixed and compares Logistic
Regression and RBF SVM for three representations. Spectral-only uses 100 PCA
inputs, noise-only uses 53 standardized inputs, and fusion uses 153 inputs.
The classifier grids and fold construction follow the same procedure; selected
hyperparameters may differ. This comparison is separate from the earlier
LogisticRegressionCV representation study.

{% include research_noise_chart.html %}

<details class="data-details"><summary>Original noise classification figure</summary>
{% include figure.html src="/docs/figures/noise/noise_classification.png" alt="Original stored noise-feature classification comparison and best-model confusion matrix" caption="Original publication figure, retained unchanged. The grouped chart above and full table use its underlying CSV records." %}
</details>

## Best observed configuration

<div class="best-result"><div><p class="eyebrow">Current face test set</p><h3>{{ research.best.classifier }}</h3><p class="score">{{ research.best.accuracy_display }}</p><p>{{ research.best.description }}.</p><p><strong>ROC AUC {{ research.best.auc_display }}</strong> · F1 {{ research.best.f1_display }}</p><p><strong>95% Wilson accuracy interval: {{ research.best.ci_display }}</strong></p><p>Precision {{ research.best.precision | round: 4 }} · Recall {{ research.best.recall | round: 4 }}</p><p class="small">Exact stored AUC: {{ research.best.roc_auc }}.<br>Exact stored F1: {{ research.best.f1 }}.</p></div><div><table class="confusion"><caption>Confusion matrix · rows: actual class; columns: predicted class</caption><thead><tr><th scope="col">Actual / predicted</th><th scope="col">REAL</th><th scope="col">FAKE</th></tr></thead><tbody><tr><th scope="row">REAL</th><td class="correct">{{ research.best.tn }}</td><td>{{ research.best.fp }}</td></tr><tr><th scope="row">FAKE</th><td>{{ research.best.fn }}</td><td class="correct">{{ research.best.tp }}</td></tr></tbody></table><p class="small">FAKE is the positive class. Off-diagonal cells are errors; diagonal cells are correct predictions.</p></div></div>

## Statistical uncertainty and paired comparisons

{% include research_paired_tests.html %}

## Interpretation

The observed fusion gain is consistent with complementary predictive information
in these residual and spectral statistics: the best configuration combines both. RBF SVM has the highest observed
accuracy in each of the three compared spectral feature sets. Nonlinear separation is useful here, but the result does not identify a
universal generator artifact. Weaker performance from the evaluated KNN, Naive
Bayes, and tree configurations may relate to correlated or individually weak
features; that explanation remains an interpretation, not a measured cause.

The headline progression combines two different training procedures. Its
LogisticRegressionCV results and PCA/classifier results should not be treated as
a controlled ablation. The spectral experiments publish no ROC curves, confidence
intervals, or significance tests. The noise-residual experiment, which reruns the
spectral baseline with the same fold-fitted pipeline, reports 95% Wilson intervals
and exact paired McNemar tests; with several comparisons on a reused test set,
these p-values are evidence, not a final confirmation.

## Limitations

- The main classification study covers one face dataset and one generator family.
- Native 256 × 256 resolution and JPEG processing may reduce usable fine detail.
- The current test set has been inspected repeatedly during research choices.
- An untouched final holdout, cross-generator generalization, and robustness to
  compression or resizing remain unestablished.
- CIFAKE and face analyses differ in content, resolution, and generators.
- Feature comparison and classifier comparison have different scaler/CV fit scopes.
- Noise-residual features summarize downsampled, JPEG-compressed images; they may
  reflect content, sharpness, or processing differences rather than sensor noise.
  The spectral + noise RBF SVM selected C = 100, the edge of its grid.

## Current progress and next steps

DSP extraction, feature comparison, six-classifier searches, the noise-residual
study, and reproducibility validation are complete. Planned work includes a final
untouched holdout, controlled compression/resizing experiments (including the
robustness of noise features to recompression), and further frequency-level
interpretation. [Project history](../progress.md) records the
original proposal changes and planned study details.

## Experimental records

<ul class="link-list"><li><a href="{{ '/docs/results/faces_metrics.csv' | relative_url }}">Feature metrics CSV</a></li><li><a href="{{ '/docs/results/task3_metrics.csv' | relative_url }}">Classifier metrics CSV</a></li><li><a href="{{ '/docs/results/faces_metadata.json' | relative_url }}">Feature provenance JSON</a></li><li><a href="{{ '/docs/results/task3_metadata.json' | relative_url }}">Classifier provenance JSON</a></li><li><a href="{{ '/docs/results/noise_metrics.csv' | relative_url }}">Noise-residual metrics CSV</a></li><li><a href="{{ '/docs/results/noise_paired_tests.csv' | relative_url }}">Noise-residual paired tests CSV</a></li><li><a href="{{ '/docs/results/noise_metadata.json' | relative_url }}">Noise-residual provenance JSON</a></li></ul>

[Detailed face analysis](rajuface.md) · [CIFAKE method check](cifake.md) ·
[Original classifier figure](../../docs/figures/task3/classifiers.png) ·
[Technical feature report](../../docs/task2.md) · [Technical classifier report](../../docs/task3.md) ·
[Technical noise-residual report](../../docs/task4.md)
