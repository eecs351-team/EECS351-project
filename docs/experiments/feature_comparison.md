---
title: DSP feature comparison workflow
---

<span id="dsp-feature-comparison" class="legacy-anchor" aria-hidden="true"></span>

`src.experiments.feature_comparison` loads distinct face parquet shards, decodes
JPEGs at native 256 x 256, exports the five stored feature arrays, and evaluates
twelve basic, extended, diagnostic, and compression-control groups with the
original `StandardScaler + LogisticRegressionCV` procedure.

```bash
python -m src.experiments.feature_comparison --train-per-class 5000 --test-per-class 1000 --seed 42 --output-dir outputs/faces-new
```

The CLI default remains 2,500 training images per class; the historical run used
5,000. `--train-file`, `--test-file`, `--recompress-quality`, counts, seed and
output arguments are unchanged. JPEG recompression removes the JPEG-only model
from the comparison. All other features and nine figures remain available.

The combined group is 11 band + 127 **unwindowed** radial + 1024 DCT-block + 32
grid values. `features/{train,test}_features.npz` can be read directly by
[classifier comparison](classifier_comparison.md), including previously saved
exports. Current CSV/JSON/NPZ schemas and staged-copy output policy are preserved.

The [full results and research discussion](../task2.md) retain their published URL.
See [architecture](../architecture.md) for definitions and the preserved scaler
fit scope, and [reproducibility](../reproducibility.md) for setup and checks.
