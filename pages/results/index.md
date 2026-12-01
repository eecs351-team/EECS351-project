---
title: Results
layout: research_page
nav_order: 4
nav_section: results
has_children: true
research_charts: true
description: "From observed spectral structure to measured classification performance. All numerical comparisons use the published experiment records."
---
<span id="main-findings-so-far" class="legacy-anchor" aria-hidden="true"></span>
<span id="results-and-discussion" class="legacy-anchor" aria-hidden="true"></span>
<span id="why-accuracy-is-limited" class="legacy-anchor" aria-hidden="true"></span>
{% assign research = site.data.research %}
<div class="note-panel"><p><strong>Scope of these results.</strong> {{ research.totals.train }} balanced training images and {{ research.totals.test }} test images from separate face dataset shards, seed {{ research.seed }}. REAL = 0; FAKE = 1. The current test set has informed research decisions; these scores are not a final untouched-holdout or cross-generator evaluation.</p></div>

<nav aria-label="Results sections"><ul class="link-list"><li><a href="#frequency-domain-observations">Frequency observations</a></li><li><a href="#dsp-feature-comparison">Feature comparison</a></li><li><a href="#classifier-comparison">Classifier comparison</a></li><li><a href="#limitations">Limitations</a></li></ul></nav>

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

## Best observed configuration

<div class="best-result"><div><p class="eyebrow">Current face test set</p><h3>{{ research.best.classifier }}</h3><p class="score">{{ research.best.accuracy_display }}</p><p>Combined spectral features · {{ research.best.n_features }} original dimensions · {{ research.best.n_inputs }} PCA inputs.</p><p><strong>ROC AUC {{ research.best.auc_display }}</strong> · F1 {{ research.best.f1_display }}</p><p class="small">Exact stored AUC: {{ research.best.roc_auc }}.<br>Exact stored F1: {{ research.best.f1 }}.</p></div><div><table class="confusion"><caption>Confusion matrix · rows: actual class; columns: predicted class</caption><thead><tr><th scope="col">Actual / predicted</th><th scope="col">REAL</th><th scope="col">FAKE</th></tr></thead><tbody><tr><th scope="row">REAL</th><td class="correct">{{ research.best.tn }}</td><td>{{ research.best.fp }}</td></tr><tr><th scope="row">FAKE</th><td>{{ research.best.fn }}</td><td class="correct">{{ research.best.tp }}</td></tr></tbody></table><p class="small">FAKE is the positive class. Off-diagonal cells are errors; diagonal cells are correct predictions.</p></div></div>

## Interpretation

RBF SVM has the highest observed accuracy in each of the three compared feature
sets. Nonlinear separation is useful here, but the result does not identify a
universal generator artifact. Weaker performance from the evaluated KNN, Naive
Bayes, and tree configurations may relate to correlated or individually weak
features; that explanation remains an interpretation, not a measured cause.

The headline progression combines two different training procedures. Its
LogisticRegressionCV results and PCA/classifier results should not be treated as
a controlled ablation. No ROC curve, confidence interval, or significance test
has been reconstructed from aggregate metrics.

## Limitations

- The main classification study covers one face dataset and one generator family.
- Native 256 × 256 resolution and JPEG processing may reduce usable fine detail.
- The current test set has been inspected repeatedly during research choices.
- An untouched final holdout, cross-generator generalization, and robustness to
  compression or resizing remain unestablished.
- CIFAKE and face analyses differ in content, resolution, and generators.
- Feature comparison and classifier comparison have different scaler/CV fit scopes.

## Current progress and next steps

DSP extraction, feature comparison, six-classifier searches, and reproducibility
validation are complete. Planned work includes a final untouched holdout,
controlled compression/resizing experiments, noise-residual features, and further
frequency-level interpretation. [Project history](../progress.md) records the
original proposal changes and planned study details.

## Experimental records

<ul class="link-list"><li><a href="{{ '/docs/results/faces_metrics.csv' | relative_url }}">Feature metrics CSV</a></li><li><a href="{{ '/docs/results/task3_metrics.csv' | relative_url }}">Classifier metrics CSV</a></li><li><a href="{{ '/docs/results/faces_metadata.json' | relative_url }}">Feature provenance JSON</a></li><li><a href="{{ '/docs/results/task3_metadata.json' | relative_url }}">Classifier provenance JSON</a></li></ul>

[Detailed face analysis](rajuface.md) · [CIFAKE method check](cifake.md) ·
[Original classifier figure](../../docs/figures/task3/classifiers.png) ·
[Technical feature report](../../docs/task2.md) · [Technical classifier report](../../docs/task3.md)
