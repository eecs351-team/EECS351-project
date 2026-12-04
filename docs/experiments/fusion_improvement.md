---
title: Fusion improvement search
---

`src.experiments.fusion_improvement` tests whether the current spectral + noise
RBF SVM can be improved without selecting parameters on the already inspected
test set. It creates a deterministic holdout from unused records in the same test
shard and excludes every record used by the published 2,000-image reference set.

## Protocol

- Reuse the existing spectral NPZ files so the baseline rows remain unchanged.
- Decode only those cached records to extract the 53 original noise features and
  the new 56 multiscale residual features.
- Extract 63 angular/quadrant/radial-shape spectral features from the same images.
- Select every model and hyperparameter with repeated stratified CV on training
  records only.
- Report the previously used test set as `reference`, but compare improvements on
  the disjoint `holdout`.

The five stages are:

1. tune `C`, `gamma`, and a residual-block weight;
2. compare PCA dimensions and whitening;
3. compare residual-block weights;
4. search the richer angular + multiscale feature representation;
5. stack spectral, noise, and rich-feature RBF SVMs with out-of-fold scores.

## Run

```bash
# Fast integration check
python -m src.experiments.fusion_improvement \
  --train-per-class 100 --reference-per-class 50 --holdout-per-class 50 \
  --output-dir outputs/fusion_improvement_smoke --cv-repeats 1

# Published-scale comparison
python -m src.experiments.fusion_improvement \
  --train-per-class 5000 --reference-per-class 1000 --holdout-per-class 1000 \
  --output-dir outputs/fusion_improvement --cv-repeats 1
```

The extractor caches `features/{train,reference,holdout}_features.npz`; reruns
reuse them unless `--force-rebuild` is supplied.

## Outputs

- `metrics.csv`: CV, reference, and disjoint-holdout metrics for every candidate.
- `paired_tests.csv`: exact McNemar comparisons against the published baseline.
- `pca_sweep.csv`, `weight_sweep.csv`: selection diagnostics.
- `metadata.json`: protocol, dimensions, selected parameters, and versions.
- `holdout_records.json`: excluded reference IDs and the new holdout IDs.

The workflow is an experiment, not a replacement for the published Task 2-4
artifacts. Any result should be reviewed before it is promoted to the canonical
website tables.
## Full experiment result

Configuration: 5,000 REAL + 5,000 FAKE training images, the previously inspected
1,000 + 1,000 reference images, and a disjoint 1,000 + 1,000 holdout from unused
records in the same test shard. Seed 42; one repeated stratified 5-fold schedule;
all model selection used training CV only.

| Model | CV accuracy | Reference | Disjoint holdout |
| --- | ---: | ---: | ---: |
| Published-style PCA100 RBF SVM | 77.97% | 78.30% | 78.50% |
| Block-aware C/gamma/weight tuning | 80.26% | 79.25% | 80.85% |
| Angular + multiscale RBF SVM | 83.08% | 80.95% | 82.25% |
| OOF spectral/noise/rich stack | **83.61%** | **82.40%** | **83.60%** |

The best OOF stack reaches 83.60% holdout accuracy, 0.834 F1, 0.913 ROC AUC,
and a 95% Wilson interval of 81.91%-85.16%. Against the published-style baseline
on the same records, the exact McNemar comparisons are:

| Record set | Baseline | OOF stack | Baseline-only correct | Stack-only correct | p-value |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previously inspected reference | 78.30% | 82.40% | 89 | 171 | 4.1e-7 |
| Disjoint holdout | 78.50% | 83.60% | 90 | 192 | 1.2e-9 |

The gain is therefore not explained by better accuracy on the old test set alone.
The holdout records are disjoint from the existing reference subset, although
they still share the same dataset and generator family. Meta-CV uses out-of-fold
base scores and is an approximate estimate; final holdout predictions refit every
base model on all training rows.
Evidence: [metrics](../results/fusion_improvement_metrics.csv),
[paired tests](../results/fusion_improvement_paired_tests.csv),
[PCA sweep](../results/fusion_improvement_pca_sweep.csv),
[weight sweep](../results/fusion_improvement_weight_sweep.csv), and
[metadata](../results/fusion_improvement_metadata.json).