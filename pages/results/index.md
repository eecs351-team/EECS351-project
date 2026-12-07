---
title: Results
layout: research_page
nav_section: results
research_charts: true
description: "Reference and disjoint-holdout evidence for spectral, residual, and improved OOF-stacked face classification."
---
<span id="main-findings-so-far" class="legacy-anchor" aria-hidden="true"></span>
<span id="results-and-discussion" class="legacy-anchor" aria-hidden="true"></span>
<span id="why-accuracy-is-limited" class="legacy-anchor" aria-hidden="true"></span>
{% assign research = site.data.research %}
{% assign improvement = site.data.fusion_improvement %}
<p class="evaluation-scope">{{ research.totals_display.train }} balanced training images; {{ research.totals_display.test }} previously inspected reference images; {{ improvement.counts_display.holdout }} disjoint-holdout images from unused test-shard records; seed {{ research.seed }}. Every candidate in the improved comparison uses the same fixed records within each split, and all selection uses training CV only.</p>
<nav aria-label="Results sections"><ul class="link-list"><li><a href="#frequency-domain-observations">Spectra</a></li><li><a href="#dsp-feature-comparison">Features</a></li><li><a href="#classifier-comparison">Classifiers</a></li><li><a href="#noise-residual-features">Residuals</a></li><li><a href="#spectralnoise-fusion">Reference fusion</a></li><li><a href="#improved-fusion">Improved fusion</a></li><li><a href="#limitations">Limits</a></li></ul></nav>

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
RBF SVM on the reference images. The brightness relationship below illustrates
why these statistics should not be interpreted as isolated sensor noise.

{% include figure.html src="/docs/figures/noise/noise_level.png" scroll=true alt="Residual variance versus brightness and distributions of the wavelet MAD estimate for real and generated faces" caption="REAL faces show more residual variance at mid brightness. Both class curves fall with brightness, unlike raw shot-noise variance." %}

<details class="data-details" markdown="block"><summary>Residual examples, effect sizes, and autocorrelation</summary>

{% include figure.html src="/docs/figures/noise/noise_examples.png" alt="A real and generated face with Gaussian residuals and magnified crops" caption="Edges, hair, and texture remain after Gaussian smoothing is subtracted." %}

{% include figure.html src="/docs/figures/noise/noise_effects.png" scroll=true alt="Per-feature Cohen's d and spatial-grid residual level differences" caption="Training-set effects describe class differences without isolating a generator or sensor mechanism." %}

{% include figure.html src="/docs/figures/noise/noise_acf.png" scroll=true alt="Class-average Gaussian-residual autocorrelation and its difference at neighboring pixel lags" caption="Lag patterns describe spatial correlation beyond a single level estimate." %}

[Residual definitions and discussion](../../docs/task4.md).
</details>

## Reference-set spectral–noise fusion

Combining the original representations improves both evaluated classifiers on
the fixed reference set. Spectral-only, noise-only, and fusion use 100, 53, and
153 model inputs respectively.

{% include research_noise_chart.html %}

<span id="best-observed-configuration" class="legacy-anchor" aria-hidden="true"></span>
<div class="best-result"><div><h3>Best published reference configuration</h3><p>{{ research.best.classifier }} · spectral + noise</p><p><strong>{{ research.best.accuracy_display }} accuracy · {{ research.best.auc_display }} ROC AUC · {{ research.best.f1_display }} F1</strong></p><p class="small">95% Wilson accuracy interval: {{ research.best.ci_display }}.<br>Precision {{ research.best.precision | round: 4 }} · Recall {{ research.best.recall | round: 4 }}. FAKE is the positive class.</p></div><table class="confusion"><caption>Actual class (rows) / predicted class (columns)</caption><thead><tr><th scope="col">Actual / predicted</th><th scope="col">REAL</th><th scope="col">FAKE</th></tr></thead><tbody><tr><th scope="row">REAL</th><td class="correct">{{ research.best.tn }}</td><td>{{ research.best.fp }}</td></tr><tr><th scope="row">FAKE</th><td>{{ research.best.fn }}</td><td class="correct">{{ research.best.tp }}</td></tr></tbody></table></div>

<details class="data-details" markdown="block"><summary>Original classification figures</summary>

{% include figure.html src="/docs/figures/noise/noise_classification.png" scroll=true alt="Original noise classification comparison and best confusion matrix" caption="Unchanged publication figure; the interactive comparison uses its underlying CSV records." %}

[Original six-classifier figure](../../docs/figures/task3/classifiers.png).
</details>

## Reference-set paired comparisons

{% include research_paired_tests.html %}

<span id="improved-fusion" class="legacy-anchor" aria-hidden="true"></span>
## Improved fusion and disjoint holdout

The follow-up keeps the baseline pipeline intact, then improves one layer at a time:
block-aware tuning, richer spectral and residual descriptors, and finally an OOF
RBF-SVM stack. The original 2,000 reference images remain available for direct
historical comparison; a disjoint 2,000-image holdout checks whether the gain
persists on records not used by the reference subset.

{% include research_improvement_composition.html %}

### Improvement sequence

- **Block-aware tuning.** Search C, gamma, PCA dimension, whitening, and residual-block weight. The selected base model uses C = {{ improvement.selected.block_search.C }}, gamma = {{ improvement.selected.block_search.gamma }}, residual weight = {{ improvement.selected.block_search.weight }}, and {{ improvement.selected.pca.components }} spectral PCA components.
- **Angular spectral detail.** Add 63 descriptors for direction, quadrant asymmetry, spectral slope, curvature, entropy, and peaks.
- **Multiscale residual detail.** Add 56 descriptors across Gaussian, median, and wavelet residuals, including scale ratios, shape statistics, and autocorrelation.
- **OOF stacking.** Generate out-of-fold scores from spectral-only, noise-only, and rich-feature RBF SVMs, then combine them with a logistic meta-model.

{% include research_improvement_chart.html %}

<div class="table-scroll" tabindex="0" role="region" aria-label="Selected rich-feature and stacking settings" markdown="block">

| Stage | Selected settings |
| --- | --- |
| Rich-feature RBF SVM | C = {{ improvement.selected.rich_search.C }}; gamma = {{ improvement.selected.rich_search.gamma }}; residual weight = {{ improvement.selected.rich_search.weight }}; {{ improvement.selected.params.rich_features.params.components }} spectral PCA components |
| Spectral stack branch | C = {{ improvement.selected.stack.spectral.C }}; gamma = {{ improvement.selected.stack.spectral.gamma }}; {{ improvement.selected.stack.spectral.pca_components }} PCA components |
| Noise stack branch | C = {{ improvement.selected.stack.noise.C }}; gamma = {{ improvement.selected.stack.noise.gamma }} |
| Meta-model | Logistic Regression with C = {{ improvement.selected.stack.meta.C }} |

</div>

{% include research_improvement_pairs.html %}

<span id="best-improved-configuration" class="legacy-anchor" aria-hidden="true"></span>
<div class="best-result"><div><h3>Best disjoint-holdout configuration</h3><p>{{ improvement.best.model_label }}</p><p><strong>{{ improvement.best.accuracy_display }} accuracy · {{ improvement.best.auc_display }} ROC AUC · {{ improvement.best.f1_display }} F1</strong></p><p class="small">95% Wilson accuracy interval: {{ improvement.best.ci_display }}.<br>Precision {{ improvement.best.precision | round: 4 }} · Recall {{ improvement.best.recall | round: 4 }}. The same configuration reaches {{ improvement.best_reference.accuracy_display }} on the previously inspected reference set.</p></div><table class="confusion"><caption>Disjoint holdout · actual class (rows) / predicted class (columns)</caption><thead><tr><th scope="col">Actual / predicted</th><th scope="col">REAL</th><th scope="col">FAKE</th></tr></thead><tbody><tr><th scope="row">REAL</th><td class="correct">{{ improvement.best.tn }}</td><td>{{ improvement.best.fp }}</td></tr><tr><th scope="row">FAKE</th><td>{{ improvement.best.fn }}</td><td class="correct">{{ improvement.best.tp }}</td></tr></tbody></table></div>

<span id="interpretation" class="legacy-anchor" aria-hidden="true"></span>
## Limitations

- One face dataset and one generator family limit the evaluation scope.
- The reference set has informed earlier research decisions. The disjoint holdout was not used for this experiment's selection, but it remains from the same dataset and generator family.
- Compression, resizing, cross-dataset, and unseen-generator robustness remain unestablished. Residual features may reflect content or processing differences.
- Feature comparison and classifier/fusion studies have different scaler/CV fit scopes. Their historical progression is not a controlled single-variable ablation.
- The best block-aware and rich-feature SVM searches select C = 300, the edge of the tested grid; wider search may change the result slightly.
- Meta-CV uses out-of-fold base scores and is an approximate estimate; final reference and holdout predictions refit every base model on all training rows.

<span id="current-progress-and-next-steps" class="legacy-anchor" aria-hidden="true"></span>
[Project history and planned independent evaluation](../progress.md) records the
remaining robustness and cross-generator work.

## Experimental records

<details class="data-details" markdown="block"><summary>CSV and JSON downloads</summary>

- {% include icon.html name="download" %} [Feature metrics](../../docs/results/faces_metrics.csv) · [metadata](../../docs/results/faces_metadata.json)
- {% include icon.html name="download" %} [Classifier metrics](../../docs/results/task3_metrics.csv) · [metadata](../../docs/results/task3_metadata.json)
- {% include icon.html name="download" %} [Reference fusion metrics](../../docs/results/noise_metrics.csv) · [metadata](../../docs/results/noise_metadata.json) · [paired tests](../../docs/results/noise_paired_tests.csv)
- {% include icon.html name="download" %} [Improved fusion metrics](../../docs/results/fusion_improvement_metrics.csv) · [metadata](../../docs/results/fusion_improvement_metadata.json) · [paired tests](../../docs/results/fusion_improvement_paired_tests.csv)
- {% include icon.html name="download" %} [PCA sweep](../../docs/results/fusion_improvement_pca_sweep.csv) · [weight sweep](../../docs/results/fusion_improvement_weight_sweep.csv)

</details>

[Feature report](../../docs/task2.md) · [Classifier report](../../docs/task3.md) ·
[Residual report](../../docs/task4.md) · [Improved fusion guide](../../docs/experiments/fusion_improvement.md) ·
[CIFAKE observations](cifake.md)