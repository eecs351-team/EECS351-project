---
title: Noise-residual workflow
---

<span id="noise-residual-features" class="legacy-anchor" aria-hidden="true"></span>

`src.experiments.noise_residual` decodes the same seeded face images as the
feature comparison (in RGB), estimates broad structure with low-pass
filtering, and describes fine residual variation with 53 numbers in six groups
(`src.features.noise`). It evaluates the noise groups with Logistic Regression,
and the full noise set, the combined spectral set, and spectral + noise with
Logistic Regression and the RBF SVM.

```bash
# The feature comparison must have run first with the same shards, counts, and seed;
# its train/test NPZ supply the 1,194 spectral columns.
python -m src.experiments.feature_comparison --train-per-class 5000 --test-per-class 1000 --seed 42 --output-dir outputs/faces-new
python -m src.experiments.noise_residual --spectral-dir outputs/faces-new/features --seed 42 --output-dir outputs/noise-new
```

Classifier comparison need not run first. Residuals can include noise, edges,
texture, and processing/compression artifacts; they are not isolated sensor noise.

The recorded run took about 15 minutes on an 8-core laptop: roughly 11 for feature extraction and the
rest for the RBF SVM searches. `--lr-only` skips the SVM. Without matching
spectral features (missing directory) the two spectral sets are skipped; spectral
NPZ files that contain different images or a different order are rejected.

Model selection matches the classifier comparison: StandardScaler, conditional
PCA, and the classifier fitted inside five shuffled stratified training folds.
For spectral + noise, only the 1,194 spectral columns are reduced to 100 PCA
components; the 53 noise columns are standardized and passed through
(`models.model_selection.make_joint_search`). The `spectral` rows therefore
reproduce the classifier comparison's combined-feature rows exactly.

Outputs (default `outputs/noise_residual`):

- `metrics.csv`: one row per feature set and classifier, with 95% Wilson
  intervals for accuracy.
- `paired_tests.csv`: exact McNemar tests for spectral vs. spectral + noise and
  spectral vs. noise only, on the same 2,000 test images.
- `features/{train,test}_noise_features.npz`, `features/test_correct.npz`.
- `figures/`: residual examples, noise level function, residual autocorrelation,
  per-feature effect sizes, and the classification heat map.
- `metadata.json`: counts, filter definitions, feature names, and versions.

The [full results and discussion](../task4.md) are published separately.
See [reproducibility](../reproducibility.md) and [architecture](../architecture.md).
