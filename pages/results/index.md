---
title: Results
layout: research_page
nav_section: results
research_charts: true
description: "What richer DSP features, nonlinear classifiers, and complementary predictions contribute to face classification."
---
<span id="main-findings-so-far" class="legacy-anchor" aria-hidden="true"></span>
<span id="results-and-discussion" class="legacy-anchor" aria-hidden="true"></span>
<span id="why-accuracy-is-limited" class="legacy-anchor" aria-hidden="true"></span>
{% assign research = site.data.research %}
{% assign improvement = site.data.fusion_improvement %}
{% assign coarse = research.features | where: 'key', 'band' | first %}
{% assign combined = research.features | where: 'key', 'combined' | first %}

## Final result at a glance

The **OOF spectral / noise / rich stack** reaches
**{{ improvement.best.accuracy_display }} accuracy on {{ improvement.counts_display.holdout }} disjoint-holdout images**.
Three RBF SVMs contribute decision scores to a Logistic Regression meta-model.

<div class="metric-strip result-headline">
  <dl class="metrics">
    <div><dt>Holdout accuracy</dt><dd>{{ improvement.best.accuracy_display }}</dd></div>
    <div><dt>ROC AUC</dt><dd>{{ improvement.best.auc_display }}</dd></div>
    <div><dt>F1 · FAKE positive</dt><dd>{{ improvement.best.f1_display }}</dd></div>
  </dl>
  <p class="metric-note small">95% Wilson accuracy interval: <strong>{{ improvement.best.ci_display | replace: '-', '–' }}</strong>. {{ improvement.counts_display.train }} balanced training images; selection uses training CV only. The holdout shares the FFHQ/StyleGAN dataset and generator family.</p>
</div>

<nav aria-label="Results sections"><ul class="link-list"><li><a href="#spectral-feature-representation">1 · Spectral features</a></li><li><a href="#classifier-comparison">2 · Classifiers</a></li><li><a href="#residual-features-and-feature-fusion">3 · Reference fusion</a></li><li><a href="#progressive-model-improvement">4 · Holdout progression</a></li><li><a href="#final-model-evaluation">5 · Final evaluation</a></li><li><a href="#limitations">Interpretation &amp; limits</a></li></ul></nav>

<p class="evaluation-scope">Read the evidence in two parts: the first three comparisons use {{ research.totals_display.test }} previously inspected <strong>reference images</strong>; the four-stage follow-up uses {{ improvement.counts_display.holdout }} additional, <strong>disjoint holdout records</strong>. Every candidate uses the same records within its comparison. <a href="{{ '/pages/methods/' | relative_url }}">Methods explains the matching feature and model progression.</a></p>

## Spectral feature representation

<span id="dsp-feature-comparison" class="legacy-anchor" aria-hidden="true"></span>
Keeping radial, cosine-coefficient,
and spatial structure raises observed accuracy from **{{ coarse.accuracy_display }}**
with all 11 band features to **{{ combined.accuracy_display }}** with the combined
1,194-feature representation. Log-DCT blocks and Hann radial features also
outperform the coarse summaries.

{% include research_feature_chart.html %}

This is the historical **LogisticRegressionCV feature experiment**, without PCA.
StandardScaler fits the whole training matrix before its internal folds. Later
classifier and fusion experiments fit preprocessing inside folds, so the
cross-study progression is **not a controlled single-variable ablation**.

<span id="frequency-domain-observations" class="legacy-anchor" aria-hidden="true"></span>
<details class="data-details" markdown="block"><summary>Spectral diagnostics: Hann tapering, radial profiles, and spatial grids</summary>

<h3 id="hann-window-comparison">Hann window comparison</h3>

{% include research_compare.html %}

Tapering reduces boundary-related frequency-axis structure. Hann radial is a
separate experiment; the combined 1,194-feature vector retains unwindowed radial
FFT. Similar-looking class-average spectra do not establish a universal
generator fingerprint.

<span id="radial-spectrum-analysis" class="legacy-anchor" aria-hidden="true"></span>
{% include figure.html src="/docs/figures/faces/radial_spectrum.png" scroll=true alt="Real and fake class-average radial Fourier spectra over image frequency" caption="Radial profiles retain structure lost in broad energy bands." %}

<span id="spatial-grid-analysis" class="legacy-anchor" aria-hidden="true"></span>
{% include figure.html src="/docs/figures/faces/grid_effects.png" scroll=true alt="FFT high-frequency and wavelet fine-scale differences across a four by four face grid" caption="Regional differences vary across aligned faces; alignment and content remain possible influences." %}

The full feature table includes Hann shape-only, level-only, and JPEG table
controls. The JPEG table-only result is near chance, a limited compression-cue
control. [Detailed face observations](rajuface.md).

</details>

## Classifier comparison

With the same combined
spectral representation, RBF SVM has the highest observed accuracy among six
classifiers. Its nonlinear boundary captures patterns more effectively than
the evaluated linear models in this comparison.

{% include research_classifier_chart.html %}

Scaling and conditional PCA fit inside training folds. Combined spectral
features become 100 PCA inputs; basic bands and Hann radial retain 11 and 127
inputs. Select a representation and metric to inspect the comparison.
Accuracy and AUC have a 0.50 chance reference; F1, precision, and recall do not.

## Residual features and feature fusion

<span id="noise-residual-features" class="legacy-anchor" aria-hidden="true"></span>
<span id="spectralnoise-fusion" class="legacy-anchor" aria-hidden="true"></span>
<span id="reference-set-spectralnoise-fusion" class="legacy-anchor" aria-hidden="true"></span>
Residual features contribute information beyond the spectral representation.
On the same reference images, RBF SVM reaches
**{{ research.best_spectral.accuracy_display }} spectral-only**,
**{{ research.noise_best.accuracy_display }} residual-only**, and
**{{ research.best.accuracy_display }} with spectral + residual fusion**.
The gain supports complementary predictive value in their statistics.

{% include research_noise_chart.html %}

This original fusion model uses 100 spectral PCA components + 53 scaled residual
features = 153 inputs to one RBF SVM. Residuals include texture, edges, noise-like
variation, and processing artifacts; their predictive value does not establish
a sensor-noise mechanism.

<span id="reference-set-paired-comparisons" class="legacy-anchor" aria-hidden="true"></span>
{% include research_paired_tests.html %}

<details class="data-details" markdown="block"><summary>Original reference configuration and residual diagnostics</summary>

<span id="best-observed-configuration" class="legacy-anchor" aria-hidden="true"></span>
<div class="best-result"><div><h3 id="best-published-reference-configuration">Best published reference configuration</h3><p>{{ research.best.classifier }} · spectral + residual features</p><p><strong>{{ research.best.accuracy_display }} accuracy · {{ research.best.auc_display }} ROC AUC · {{ research.best.f1_display }} F1</strong></p><p class="small">95% Wilson interval: {{ research.best.accuracy_ci_low | times: 100 | round: 1 }}–{{ research.best.accuracy_ci_high | times: 100 | round: 1 }}%. Precision {{ research.best.precision | round: 4 }} · Recall {{ research.best.recall | round: 4 }}.</p></div><table class="confusion"><caption>Reference images · actual / predicted class</caption><thead><tr><th scope="col">Actual / predicted</th><th scope="col">REAL</th><th scope="col">FAKE</th></tr></thead><tbody><tr><th scope="row">REAL</th><td class="correct">{{ research.best.tn }}</td><td>{{ research.best.fp }}</td></tr><tr><th scope="row">FAKE</th><td>{{ research.best.fn }}</td><td class="correct">{{ research.best.tp }}</td></tr></tbody></table></div>

{% include figure.html src="/docs/figures/noise/noise_level.png" scroll=true alt="Residual variance versus brightness and distributions of the wavelet MAD estimate for real and generated faces" caption="Both class curves fall with brightness, unlike raw shot-noise variance; residual statistics should not be interpreted as isolated sensor noise." %}

{% include figure.html src="/docs/figures/noise/noise_examples.png" alt="A real and generated face with Gaussian residuals and magnified crops" caption="Edges, hair, and texture remain after Gaussian smoothing is subtracted." %}

{% include figure.html src="/docs/figures/noise/noise_effects.png" scroll=true alt="Per-feature Cohen's d and spatial-grid residual level differences" caption="Training-set effects describe class differences without isolating a generator or sensor mechanism." %}

{% include figure.html src="/docs/figures/noise/noise_acf.png" scroll=true alt="Class-average Gaussian-residual autocorrelation and its difference at neighboring pixel lags" caption="Lag patterns describe spatial correlation beyond a single level estimate." %}

{% include figure.html src="/docs/figures/noise/noise_classification.png" scroll=true alt="Original noise classification comparison and best confusion matrix" caption="Unchanged publication figure; the interactive comparison uses its underlying CSV records." %}

[Original six-classifier figure](../../docs/figures/task3/classifiers.png) ·
[Residual definitions and discussion](../../docs/task4.md).

</details>

## Progressive model improvement

<span id="improved-fusion" class="legacy-anchor" aria-hidden="true"></span>
<span id="improved-fusion-and-disjoint-holdout" class="legacy-anchor" aria-hidden="true"></span>
The follow-up tests whether gains persist beyond the inspected reference images,
comparing four distinct stages on the **same {{ improvement.counts_display.holdout }}
disjoint-holdout records**. Every choice is made with training CV; holdout records
are excluded from feature, PCA, hyperparameter, and model selection.

{% include research_improvement_chart.html %}

<h3 id="improvement-sequence">What changes at each stage?</h3>

1. **Published-style baseline:** reproduce the original spectral/residual pipeline for this follow-up.
2. **Block-aware tuning:** tune C, gamma, and residual-block weight with scaling and PCA fitted within folds; examine PCA dimension and whitening.
3. **Richer DSP features:** add 63 angular/quadrant/radial-shape spectral descriptors and 56 multiscale residual descriptors together. Spectral PCA retains {{ improvement.selected.params.rich_features.params.components }} components, alongside 109 residual values: {{ improvement.selected.params.rich_features.params.components | plus: 109 }} inputs.
4. **OOF stacking:** learn a logistic combination of three complementary RBF SVM decision scores: original spectral-only, original residual-only, and rich fused features.

The feature additions are evaluated together; this experiment does not isolate
the gain of angular descriptors from the gain of multiscale residuals. The extra
PCA/weight stage matches block-aware tuning's measured scores, so it is retained
in the records rather than displayed as another gain.

<details class="data-details" markdown="block"><summary>Selected settings, PCA and weight sweeps</summary>

| Stage | Selected settings |
| --- | --- |
| Block-aware RBF SVM | C = {{ improvement.selected.block_search.C }}; gamma = {{ improvement.selected.block_search.gamma }}; residual weight = {{ improvement.selected.block_search.weight }}; {{ improvement.selected.pca.components }} spectral PCA components |
| Rich-feature RBF SVM | C = {{ improvement.selected.rich_search.C }}; gamma = {{ improvement.selected.rich_search.gamma }}; residual weight = {{ improvement.selected.rich_search.weight }}; {{ improvement.selected.params.rich_features.params.components }} spectral PCA components |
| Spectral stack branch | C = {{ improvement.selected.stack.spectral.C }}; gamma = {{ improvement.selected.stack.spectral.gamma }}; {{ improvement.selected.stack.spectral.pca_components }} PCA components |
| Noise stack branch | C = {{ improvement.selected.stack.noise.C }}; gamma = {{ improvement.selected.stack.noise.gamma }} |
| Logistic meta-model | StandardScaler + Logistic Regression, C = {{ improvement.selected.stack.meta.C }} |

<div class="table-scroll" tabindex="0" role="region" aria-label="Training CV PCA sweep"><table><caption>PCA dimension and whitening · training CV only</caption><thead><tr><th scope="col">Spectral components</th><th scope="col">Whiten</th><th scope="col">CV accuracy</th></tr></thead><tbody>{% for row in improvement.pca_sweep %}<tr><th scope="row">{{ row.components | round }}</th><td>{{ row.whiten }}</td><td>{{ row.cv_accuracy_display }}</td></tr>{% endfor %}</tbody></table></div>

<div class="table-scroll" tabindex="0" role="region" aria-label="Training CV residual weight sweep"><table><caption>Residual-block weights · training CV only</caption><thead><tr><th scope="col">Residual weight</th><th scope="col">CV accuracy</th></tr></thead><tbody>{% for row in improvement.weight_sweep %}<tr><th scope="row">{{ row.residual_weight }}</th><td>{{ row.cv_accuracy_display }}</td></tr>{% endfor %}</tbody></table></div>

[PCA sweep CSV](../../docs/results/fusion_improvement_pca_sweep.csv) ·
[Weight sweep CSV](../../docs/results/fusion_improvement_weight_sweep.csv).

</details>

## Final model evaluation

<span id="best-improved-configuration" class="legacy-anchor" aria-hidden="true"></span>
<div class="best-result"><div><h3 id="best-disjoint-holdout-configuration">OOF stack · disjoint holdout</h3><p><strong>{{ improvement.best.accuracy_display }} accuracy · {{ improvement.best.auc_display }} ROC AUC · {{ improvement.best.f1_display }} F1</strong></p><p>95% Wilson accuracy interval: <strong>{{ improvement.best.ci_display | replace: '-', '–' }}</strong>.</p><p>Precision <strong>{{ improvement.best.precision | round: 4 }}</strong> · Recall <strong>{{ improvement.best.recall | round: 4 }}</strong>.<br>FAKE is the positive class.</p><p class="small">The same configuration reaches {{ improvement.best_reference.accuracy_display }} on the previously inspected reference set.</p></div><table class="confusion"><caption>{{ improvement.counts_display.holdout }} holdout images · actual class (rows) / predicted class (columns)</caption><thead><tr><th scope="col">Actual / predicted</th><th scope="col">REAL</th><th scope="col">FAKE</th></tr></thead><tbody><tr><th scope="row">REAL</th><td class="correct">{{ improvement.best.tn }}</td><td>{{ improvement.best.fp }}</td></tr><tr><th scope="row">FAKE</th><td>{{ improvement.best.fn }}</td><td class="correct">{{ improvement.best.tp }}</td></tr></tbody></table></div>

{% include research_improvement_pairs.html %}

The follow-up's published-style baseline reaches
{{ improvement.baseline_reference.accuracy_display }} on the reference set;
the original published fusion reached {{ research.best.accuracy_display }}.
These are separate recorded runs. The paired holdout comparison uses the
follow-up baseline and stack predictions on identical records.

## What we learned
{: #what-we-learned }

1. **Representation matters.** The 11 broad energy ratios reach {{ coarse.accuracy_display }}, while the finer spectral representation reaches {{ combined.accuracy_display }} under the same historical Logistic Regression procedure. Keeping spectral shape and spatial detail is more useful here than summarizing them into a few bands.
2. **Residual and spectral measurements complement each other.** Original residual fusion improves reference accuracy from {{ research.best_spectral.accuracy_display }} spectral-only to {{ research.best.accuracy_display }}. This supports adding fine spatial statistics, while leaving their physical cause unresolved.
3. **A better boundary and complementary scores help.** RBF SVM leads the six-classifier comparison; the final OOF stack improves on the follow-up baseline from {{ improvement.baseline_holdout.accuracy_display }} to {{ improvement.best.accuracy_display }} on identical holdout records. These are separate comparisons with different protocols, not one controlled ablation.
4. **Visual patterns need numerical evaluation.** Class distributions overlap, and the CIFAKE and face explorations can show opposite fine-detail trends. A spectrum or noise-looking residual is not a universal generator fingerprint.
5. **Evaluation design changes the claim we can make.** Training-only selection and disjoint holdout records strengthen same-dataset evidence. They do not establish performance on a new generator, compressed images, or resized inputs.

## Interpretation and limitations
{: #limitations }

<span id="interpretation" class="legacy-anchor" aria-hidden="true"></span>
Richer frequency structure improves on coarse energy summaries; residual
statistics add complementary predictive information; nonlinear classification
and OOF stacking improve the measured result. The evidence supports this
**FFHQ/StyleGAN face-classification study**, with important limits:

- **Evaluation scope:** one face dataset and one generator family. The disjoint holdout shares the reference set's dataset and test shard; it is not cross-generator or cross-dataset validation.
- **Reference reuse:** the reference images informed earlier research decisions. The additional holdout records are disjoint and excluded from selection, but cannot address dataset shift.
- **Processing sensitivity:** JPEG compression, resizing, alignment, and content can affect spectral and residual statistics. Robustness to these changes remains unestablished; residuals do not isolate sensor noise.
- **Experimental attribution:** the historical LogisticRegressionCV study and later fold-fitted studies differ in protocol. Rich spectral and residual additions are evaluated jointly, and paired p-values are unadjusted for multiple comparisons.
- **Selection uncertainty:** the best block-aware and rich-feature searches select C = {{ improvement.selected.rich_search.C }}, at the tested grid's edge. Meta-CV on OOF base scores is approximate, rather than a fully nested performance estimate.

<span id="current-progress-and-next-steps" class="legacy-anchor" aria-hidden="true"></span>
[Project history and future work](../progress.md) separates completed evaluation
from untested extensions. [CIFAKE observations](cifake.md) remain a separate initial
DSP exploration; no CIFAKE classifier was trained here.

## Experimental records

<details class="data-details" markdown="block"><summary>CSV and JSON downloads, reports, and implementation</summary>

- {% include icon.html name="download" %} [Feature metrics](../../docs/results/faces_metrics.csv) · [metadata](../../docs/results/faces_metadata.json) · [spectral report](../../docs/task2.md)
- {% include icon.html name="download" %} [Classifier metrics](../../docs/results/task3_metrics.csv) · [metadata](../../docs/results/task3_metadata.json) · [classifier report](../../docs/task3.md)
- {% include icon.html name="download" %} [Reference fusion metrics](../../docs/results/noise_metrics.csv) · [metadata](../../docs/results/noise_metadata.json) · [paired tests](../../docs/results/noise_paired_tests.csv) · [residual report](../../docs/task4.md)
- {% include icon.html name="download" %} [Improvement metrics](../../docs/results/fusion_improvement_metrics.csv) · [metadata](../../docs/results/fusion_improvement_metadata.json) · [paired tests](../../docs/results/fusion_improvement_paired_tests.csv) · [experiment guide](../../docs/experiments/fusion_improvement.md)
- {% include icon.html name="download" %} [PCA sweep](../../docs/results/fusion_improvement_pca_sweep.csv) · [weight sweep](../../docs/results/fusion_improvement_weight_sweep.csv)

</details>
