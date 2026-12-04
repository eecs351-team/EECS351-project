---
title: Results
layout: research_page
nav_section: results
research_charts: true
description: "What spectral and residual statistics reveal on the current face test set."
---
<span id="main-findings-so-far" class="legacy-anchor" aria-hidden="true"></span>
<span id="results-and-discussion" class="legacy-anchor" aria-hidden="true"></span>
<span id="why-accuracy-is-limited" class="legacy-anchor" aria-hidden="true"></span>
{% assign research = site.data.research %}
<p class="evaluation-scope">{{ research.totals_display.train }} balanced training images · {{ research.totals_display.test }} test images · seed {{ research.seed }}. This test set has informed research decisions; the results do not establish unseen-generator performance.</p>
<nav aria-label="Results sections"><ul class="link-list"><li><a href="#frequency-domain-observations">Spectra</a></li><li><a href="#dsp-feature-comparison">Features</a></li><li><a href="#classifier-comparison">Classifiers</a></li><li><a href="#noise-residual-features">Residuals</a></li><li><a href="#spectralnoise-fusion">Fusion</a></li><li><a href="#limitations">Limits</a></li></ul></nav>

## Frequency-domain observations

Class-average Fourier spectra are broadly similar, with lower fine-detail energy
for generated faces in these training summaries. They do not reveal a universal
generator fingerprint or establish a causal mechanism.

## Hann window comparison

{% include research_compare.html %}

Tapering reduces edge-related frequency-axis structure. Hann radial features are
evaluated separately; the combined representation retains unwindowed radial FFT.

<span id="radial-spectrum-analysis" class="legacy-anchor" aria-hidden="true"></span>
<span id="spatial-grid-analysis" class="legacy-anchor" aria-hidden="true"></span>
<details class="data-details" markdown="block"><summary>Radial spectrum and spatial-grid diagnostics</summary>

{% include figure.html src="/docs/figures/faces/radial_spectrum.png" scroll=true alt="Real and fake class-average radial Fourier spectra over image frequency" caption="Radial profiles retain structure lost in broad energy bands." %}

{% include figure.html src="/docs/figures/faces/grid_effects.png" scroll=true alt="FFT high-frequency and wavelet fine-scale differences across a four by four face grid" caption="Regional differences vary across aligned faces; alignment and content remain possible influences." %}

Hann shape-only, level-only, and JPEG controls remain in the full feature table.
The [detailed face analysis](rajuface.md) discusses these diagnostics.
</details>

## DSP feature comparison

Keeping finer spectral structure improves Logistic Regression in the stored
experiment. The chart follows coarse bands through radial and combined features;
all twelve groups, including controls, remain in the table.

{% include research_feature_chart.html %}

StandardScaler fits the whole training matrix before LogisticRegressionCV's
internal folds, without PCA. This procedure differs from the comparisons below.
The JPEG table-only result is near chance, a limited compression-cue control.

## Classifier comparison

RBF SVM gives the highest observed accuracy across the three compared spectral
sets. Select a representation and metric to inspect all six classifiers.
StandardScaler and conditional PCA fit inside training folds; combined features
use 100 PCA inputs, while basic and Hann radial use 11 and 127 inputs.

{% include research_classifier_chart.html %}

<p class="small">All scores use a 0–1 scale. Accuracy and AUC have a 0.50 chance reference; F1, precision, and recall do not.</p>

## Noise-residual features

Residuals summarize fine texture, edges, noise, and processing artifacts.
Together, 53 descriptors reach **{{ research.noise_best.accuracy_display }}** with
RBF SVM on the same test images. The brightness relationship below illustrates
why these statistics should not be interpreted as isolated sensor noise.

{% include figure.html src="/docs/figures/noise/noise_level.png" scroll=true alt="Residual variance versus brightness and distributions of the wavelet MAD estimate for real and generated faces" caption="REAL faces show more residual variance at mid brightness. Both class curves fall with brightness, unlike raw shot-noise variance." %}

<details class="data-details" markdown="block"><summary>Residual examples, effect sizes, and autocorrelation</summary>

{% include figure.html src="/docs/figures/noise/noise_examples.png" alt="A real and generated face with Gaussian residuals and magnified crops" caption="Edges, hair, and texture remain after Gaussian smoothing is subtracted." %}

{% include figure.html src="/docs/figures/noise/noise_effects.png" scroll=true alt="Per-feature Cohen's d and spatial-grid residual level differences" caption="Training-set effects describe class differences without isolating a generator or sensor mechanism." %}

{% include figure.html src="/docs/figures/noise/noise_acf.png" scroll=true alt="Class-average Gaussian-residual autocorrelation and its difference at neighboring pixel lags" caption="Lag patterns describe spatial correlation beyond a single level estimate." %}

[Residual definitions and discussion](../../docs/task4.md).
</details>

## Spectral–noise fusion

Combining both representations improves both evaluated classifiers. The grouped
comparison uses the same images and fold-fitted search procedure; selected
hyperparameters may differ. Spectral-only, noise-only, and fusion use 100, 53,
and 153 model inputs respectively.

{% include research_noise_chart.html %}

<span id="best-observed-configuration" class="legacy-anchor" aria-hidden="true"></span>
<div class="best-result"><div><h3>Best observed configuration</h3><p>{{ research.best.classifier }} · spectral + noise</p><p><strong>{{ research.best.accuracy_display }} accuracy · {{ research.best.auc_display }} ROC AUC · {{ research.best.f1_display }} F1</strong></p><p class="small">95% Wilson accuracy interval: {{ research.best.ci_display }}.<br>Precision {{ research.best.precision | round: 4 }} · Recall {{ research.best.recall | round: 4 }}. FAKE is the positive class.</p></div><table class="confusion"><caption>Actual class (rows) / predicted class (columns)</caption><thead><tr><th scope="col">Actual / predicted</th><th scope="col">REAL</th><th scope="col">FAKE</th></tr></thead><tbody><tr><th scope="row">REAL</th><td class="correct">{{ research.best.tn }}</td><td>{{ research.best.fp }}</td></tr><tr><th scope="row">FAKE</th><td>{{ research.best.fn }}</td><td class="correct">{{ research.best.tp }}</td></tr></tbody></table></div>

<details class="data-details" markdown="block"><summary>Original classification figures</summary>

{% include figure.html src="/docs/figures/noise/noise_classification.png" scroll=true alt="Original noise classification comparison and best confusion matrix" caption="Unchanged publication figure; the interactive comparison uses its underlying CSV records." %}

[Original six-classifier figure](../../docs/figures/task3/classifiers.png).
</details>

## Statistical uncertainty and paired comparisons

{% include research_paired_tests.html %}

<span id="interpretation" class="legacy-anchor" aria-hidden="true"></span>
## Limitations

- One face dataset and one generator family limit the evaluation scope.
- The reused test set is not an untouched final validation set. Several paired
  comparisons were examined without a multiple-comparison adjustment.
- Compression, resizing, cross-dataset, and unseen-generator robustness remain
  unestablished. Residual features may reflect content or processing differences.
- Feature comparison and classifier/fusion studies have different scaler/CV fit
  scopes. Their historical progression is not a controlled ablation.
- The best fusion SVM selects C = 100, the edge of its tested grid.

<span id="current-progress-and-next-steps" class="legacy-anchor" aria-hidden="true"></span>
[Project history and planned independent evaluation](../progress.md) records the
remaining robustness and holdout work.

## Experimental records

<details class="data-details" markdown="block"><summary>Original CSV and JSON downloads</summary>

- {% include icon.html name="download" %} [Feature metrics](../../docs/results/faces_metrics.csv) · [metadata](../../docs/results/faces_metadata.json)
- {% include icon.html name="download" %} [Classifier metrics](../../docs/results/task3_metrics.csv) · [metadata](../../docs/results/task3_metadata.json)
- {% include icon.html name="download" %} [Noise metrics](../../docs/results/noise_metrics.csv) · [metadata](../../docs/results/noise_metadata.json) · [paired tests](../../docs/results/noise_paired_tests.csv)

</details>

[Feature report](../../docs/task2.md) · [Classifier report](../../docs/task3.md) ·
[Residual report](../../docs/task4.md) · [CIFAKE observations](cifake.md)

## Experimental fusion follow-up

A separate advanced workflow evaluates block-aware preprocessing, angular spectral
features, multiscale residual descriptors, and OOF stacking on a 2,000-image
holdout drawn from test-shard records disjoint from the existing reference set.
All choices use training CV only. The best OOF stack reaches **83.60% holdout
accuracy**, **0.834 F1**, and **0.913 ROC AUC**; the published-style baseline on
the same holdout reaches 78.50%. This is experimental evidence from the same
FFHQ/StyleGAN dataset, not a replacement for the canonical table above or proof
of cross-generator generalization. [Protocol, results, and limitations](../../docs/experiments/fusion_improvement.html).
