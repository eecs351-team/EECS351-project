---
title: Reproducibility
layout: research_page
nav_section: reproducibility
description: "Run the same experiments, inspect the source records, and follow the numerical validation."
---
<span id="reproducibility" class="legacy-anchor" aria-hidden="true"></span>
The [GitHub repository](https://github.com/eecs351-team/EECS351-project) contains
the implementation, tests, and historical results. Python experiments use NumPy,
SciPy, PyWavelets, Pillow, PyArrow, datasets, Matplotlib, and scikit-learn.

## Environment setup

From the repository root, create a virtual environment and install the existing
requirements. The [full run guide](../docs/reproducibility.md#installation)
documents Windows, macOS/Linux, observed dependency versions, and the Windows
joblib temporary-path workaround.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Activate the new environment before the install command, or use its Python
executable directly: `.venv/Scripts/python.exe` on Windows, `.venv/bin/python`
on macOS/Linux.

## Dataset preparation

### 140k Real and Fake Faces (main dataset)

Download the two files from
[RajuFace on Hugging Face](https://huggingface.co/datasets/RajuFace/140k-Real-and-Fake-Faces)
at revision `1f99c8e831601e3a300dd3de670df23384a9be6c`. Each shard contains about
10,000 JPEG records and is approximately 290 MB.

```text
datasets/140k/validation-00000-of-00002.parquet
datasets/140k/test-00000-of-00002.parquet
```

<details markdown="block"><summary>Pinned dataset download commands · Bash</summary>

```bash
mkdir -p datasets/140k
REV=1f99c8e831601e3a300dd3de670df23384a9be6c
BASE=https://huggingface.co/datasets/RajuFace/140k-Real-and-Fake-Faces/resolve/$REV/data
curl -L -o datasets/140k/validation-00000-of-00002.parquet $BASE/validation-00000-of-00002.parquet
curl -L -o datasets/140k/test-00000-of-00002.parquet $BASE/test-00000-of-00002.parquet
```

</details>

### CIFAKE (method check)

Download [CIFAKE from Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
and extract `train/REAL`, `train/FAKE`, `test/REAL`, and `test/FAKE` under
`datasets/CIFAKE/`. A Kaggle account is required. The independent RajuFace
exploration uses streaming and needs network access instead of these local shards.

## Running the experiments

With the environment active, run from the repository root. Choose fresh output
directories. The first pair performs exploratory DSP analysis; the next pair
extracts face features and then compares classifiers using the exported NPZ files.
The last command extracts RGB-dependent residual features from the same images
and joins them to the feature-comparison exports. **Classifier comparison is not
a prerequisite for noise extraction or fusion.** Matching record IDs, row order,
labels, shards, counts, and seed are required. Without spectral exports the noise
workflow can run noise-only, but the full fusion result requires them.

```bash
python -m src.experiments.cifake_analysis --output-dir outputs/cifake-new
python -m src.experiments.rajuface_analysis --revision 1f99c8e831601e3a300dd3de670df23384a9be6c --output-dir outputs/rajuface-new

python -m src.experiments.feature_comparison --train-per-class 5000 --test-per-class 1000 --seed 42 --output-dir outputs/faces-new
python -m src.experiments.classifier_comparison --features-dir outputs/faces-new/features --seed 42 --output-dir outputs/classifiers-new
python -m src.experiments.noise_residual --spectral-dir outputs/faces-new/features --seed 42 --output-dir outputs/noise-new
```

The face feature CLI defaults to **2,500 training images per class**; the published
run explicitly uses **5,000**. CIFAKE defaults to 1,000/200 per class, and streaming
defaults to 10 per class. Commands require their stated datasets. Models are
refitted; trained classifiers are not persisted by these workflows.

## Configuration and outputs

All three reported face classification workflows use seed 42, balanced classes, and the original
feature definitions. Combined contains 1,194 inputs; the classifier comparison
reduces it to 100 PCA components. Refer to [Methods](methods/index.md#classifiers)
for the two distinct cross-validation procedures.

| Output | Purpose |
| --- | --- |
| CSV | Per-image features, summaries, or classification metrics |
| NPZ | Ordered training/test arrays and stored mean spectra |
| JSON | Counts, dataset/configuration provenance, and dependency versions |
| PNG | Scientific visualizations |

<span id="code" class="legacy-anchor" aria-hidden="true"></span>
## Software architecture

<div class="resource-grid"><section class="resource"><h3>Architecture</h3><p>Data, features, models, evaluation, visualizations, and experiment orchestration.</p><a href="{{ '/docs/architecture.html' | relative_url }}">Software structure and extension guide</a></section><section class="resource"><h3>Validation</h3><p>Frozen numerical regressions, legacy artifacts, noise-residual checks, and matched full-data comparisons.</p><a href="{{ '/docs/refactoring-report.html' | relative_url }}">Engineering and validation report</a></section><section class="resource"><h3>Published evidence</h3><p>Source-of-truth metrics and metadata remain unchanged.</p><a href="{{ '/pages/results/index.html#experimental-records' | relative_url }}">Download original CSV and JSON records</a></section></div>

## Testing and validation

The current suite contains **63 tests**, verified by discovery on December 3, 2026.
The earlier engineering report retains its dated 52-test results.

```bash
python -m unittest discover -s tests -v
```

Tests use synthetic/local fixtures and mocked streams; they do not download data.
Published dependency versions differ from the current validation environment;
the engineering report separates historical numerical drift from matched
before/after implementation equivalence.

## Raw experimental records

[Results and original CSV/JSON downloads](results/index.md#experimental-records)
provide all seven spectral and residual publication sources. Generated website
data is synchronized from these files, never from a separate JavaScript array.

## Technical documentation

- [CIFAKE workflow](../docs/experiments/cifake_analysis.md) and [original technical page](../docs/task1.md).
- [Streaming RajuFace workflow](../docs/experiments/rajuface_analysis.md) and [technical page](../docs/rajuface.md).
- [Feature comparison workflow](../docs/experiments/feature_comparison.md) and [technical report](../docs/task2.md).
- [Classifier comparison workflow](../docs/experiments/classifier_comparison.md) and [technical report](../docs/task3.md).
- [Noise-residual workflow](../docs/experiments/noise_residual.md) and [technical report](../docs/task4.md).
- [Search technical documentation](../search.md).
- [Website maintenance and local preview](../docs/website-maintenance.md).
