---
title: Classification
layout: technical_page
nav_section: methods
---


<span id="classification" class="legacy-anchor" aria-hidden="true"></span>

Model definitions and evaluation context. The canonical numerical comparisons
are on the [Results](results/index.md#classifier-comparison) page.

## Setup

Training uses 5,000 REAL and 5,000 FAKE images, with 1,000 of each class from a
separate test shard. Hyperparameters are chosen on training data. The current
test set has been inspected repeatedly during research choices; a final untouched
holdout remains planned. Balanced classes give a 50% accuracy chance baseline.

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
a limited compression-cue control. See the [canonical chart and source records](results/index.md#dsp-feature-comparison).

## Comparing classifiers

| Model | Interpretation |
| --- | --- |
| Logistic Regression | Linear probability model |
| Linear SVM | Linear separating margin |
| RBF SVM | Nonlinear similarity-based boundary |
| K-Nearest Neighbors | Labels from nearby training examples |
| Gaussian Naive Bayes | Gaussian feature distributions with conditional independence |
| Decision Tree | Threshold-based decisions |

All six models use the same scaler/PCA pipeline within each training fold. PCA
applies only above 200 input features and requests 100 components. The three
evaluated sets have 11, 127, and 1,194 original dimensions. The exact grids are in
the [classifier technical report](../docs/task3.md).

The interactive [classifier comparison](results/index.md#classifier-comparison)
and [best observed confusion matrix](results/index.md#best-observed-configuration)
are the single numerical presentation. Correlated, individually weak features may
help explain the poorer evaluated KNN, Naive Bayes, and tree results, but no causal
or significance claim follows from this comparison alone.

## Evaluation metrics

| Metric | Meaning |
| --- | --- |
| Accuracy | Fraction of correctly classified test images |
| Precision | Of predictions labeled FAKE, the fraction actually FAKE |
| Recall | Of actual FAKE images, the fraction detected |
| F1 | Harmonic mean of precision and recall |
| ROC AUC | Ranking of FAKE probabilities or signed decision scores |
| Confusion matrix | Rows: actual REAL/FAKE; columns: predicted REAL/FAKE |

FAKE = 1 is positive; REAL = 0 is negative. Aggregate records do not provide
per-image scores for reconstructing ROC or precision-recall curves. No confidence
interval or statistical significance result is claimed on this site.

[Feature technical report](../docs/task2.md) · [Classifier technical report](../docs/task3.md)
