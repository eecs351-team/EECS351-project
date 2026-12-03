---
title: Classifier comparison workflow
---

<span id="classifier-comparison" class="legacy-anchor" aria-hidden="true"></span>

`src.experiments.classifier_comparison` loads existing face feature NPZs and
compares Logistic Regression, linear SVM, RBF SVM, KNN, Gaussian Naive Bayes, and
Decision Tree on `band`, `radial_hann`, and `combined`. No image is decoded or
feature recomputed.

```bash
python -m src.experiments.classifier_comparison --features-dir outputs/faces-new/features --seed 42 --output-dir outputs/classifiers-new
```

Five shuffled stratified training folds select hyperparameters by accuracy.
StandardScaler and conditional PCA fit inside those folds. Feature widths greater
than 200 request 100 components; small-sample failures are retained. Metrics,
confusions, continuous-score ROC AUC, search/refit timings, grids, and the comparison
figure keep their existing formats. The default output stays `outputs/task3`.

The [full results and research discussion](../task3.md) retain their published URL.
Published `task3_*` result filenames and `figures/task3/` remain unchanged.
See [reproducibility](../reproducibility.md) and [architecture](../architecture.md).
