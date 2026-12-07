---
title: Classification
layout: technical_page
nav_section: methods
---


<span id="classification" class="legacy-anchor" aria-hidden="true"></span>

Model definitions and evaluation context. The numerical comparisons are on the
[Results](results/index.md) page.

## Setup

The original study trains on 5,000 REAL and 5,000 FAKE images and evaluates on
1,000 of each class from a separate test shard. The improved follow-up keeps the
same training images, retains the 2,000 reference images for direct comparison,
and adds a disjoint 2,000-image holdout from unused test-shard records. All
feature, hyperparameter, PCA, block-weight, and stacking choices use training CV.
Balanced classes give a 50% accuracy chance baseline.

## Logistic Regression

Logistic Regression estimates the probability of FAKE from a weighted feature sum:

$$
P(\text{FAKE} \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x} + b)}} .
$$

Each coefficient describes a feature's contribution in the fitted representation.
The feature-comparison procedure fits StandardScaler on the entire training set
before LogisticRegressionCV's internal five folds. Classifier comparison instead
places the scaler and conditional PCA inside the GridSearchCV pipeline.

### Basic features, compared by transform

FFT, DCT, DWT, and the complete 11-feature vector are compared using the same
Logistic Regression procedure. [All measured feature results](results/index.md#dsp-feature-comparison)
and [the original basic-feature figure](../docs/figures/faces/classification_basic.png)
remain available.

### Finer frequency features

Radial spectra, Hann variants, log-DCT blocks, spatial grids, and the combined
vector retain finer structure. Shape-only and level-only diagnostics test which
part of a Hann radial representation is useful. A JPEG table-only feature provides
a limited compression-cue control. The improved workflow adds 63 angular and
radial-shape descriptors to the spectral branch. See the
[canonical chart](results/index.md#dsp-feature-comparison) and the
[improved fusion section](results/index.md#improved-fusion).

## Comparing classifiers

| Model | Interpretation |
| --- | --- |
| Logistic Regression | Linear probability model |
| Linear SVM | Linear separating margin |
| RBF SVM | Nonlinear similarity-based boundary |
| K-Nearest Neighbors | Labels from nearby training examples |
| Gaussian Naive Bayes | Gaussian feature distributions with conditional independence |
| Decision Tree | Threshold-based decisions |
| OOF RBF-SVM stack | Logistic combination of spectral, residual, and rich-feature decision scores |

The initial six models use the same scaler/PCA pipeline within each training fold.
PCA applies only above 200 input features and requests 100 components. The three
initial sets have 11, 127, and 1,194 original dimensions. The improved fusion model
uses 1,257 spectral and 109 residual values, block-aware preprocessing, and OOF
stacking. Exact grids and selected settings are in the
[classifier technical report](../docs/task3.md) and the
[fusion improvement guide](../docs/experiments/fusion_improvement.md).

## Evaluation metrics

| Metric | Meaning |
| --- | --- |
| Accuracy | Fraction of correctly classified test images |
| Precision | Of predictions labeled FAKE, the fraction actually FAKE |
| Recall | Of actual FAKE images, the fraction detected |
| F1 | Harmonic mean of precision and recall |
| ROC AUC | Ranking of FAKE probabilities or signed decision scores |
| Confusion matrix | Rows: actual REAL/FAKE; columns: predicted REAL/FAKE |
| Wilson interval | Binomial uncertainty interval for accuracy |
| Exact McNemar test | Paired comparison on identical records |

FAKE = 1 is positive; REAL = 0 is negative. Accuracy intervals and paired
comparisons are reported for the reference fusion and improved fusion studies.
The disjoint-holdout result is strong same-dataset evidence but does not establish
cross-generator generalization.

[Feature technical report](../docs/task2.md) · [Classifier technical report](../docs/task3.md)