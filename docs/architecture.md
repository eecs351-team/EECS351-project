---
title: Software architecture
---

<span id="software-architecture" class="legacy-anchor" aria-hidden="true"></span>

The five experiments coordinate reusable functional modules. Numerical methods,
sample order, estimator settings, and historical artifact contracts are preserved.
There is no plugin framework, dataset inheritance hierarchy, or new dependency.

```text
src/
  config.py                      REAL=0, FAKE=1
  data/
    cifake.py                    Local image validation and balanced iteration
    rajuface_stream.py           Revision-pinned HF streams and bounded sampling
    face_parquet.py              JPEG decoding (grayscale or RGB), tables, balanced parquet selection
    preprocessing.py             Native Pillow grayscale / float64 normalization
  features/
    transforms.py               Validated FFT, orthonormal DCT-II, db4 DWT
    band_features.py            Eleven ordered energy/concentration features
    spectral.py                 Radial/Hann spectra, DCT blocks, grid features
    advanced_spectral.py        Angular, quadrant, and radial-shape diagnostics
    noise.py                    Noise residuals (Gaussian, median, wavelet), 53 noise features,
                                plus multiscale residual descriptors
    registry.py                 Stored groups, report groups, matrix assembly
  models/
    logistic.py                 Feature comparison's LogisticRegressionCV
    classifiers.py              Six estimators and their unchanged grids
    model_selection.py          Pipeline, conditional PCA, GridSearchCV, evaluation;
                                two-block PCA + passthrough search (make_joint_search)
    fusion_search.py            Block weighting, RBF fusion search, and OOF scores
  evaluation/
    metrics.py                  FAKE-positive metrics and continuous scores
    statistics.py               Class summaries, effect sizes, JPEG statistics,
                                Wilson intervals, exact McNemar test
  visualization/
    transforms.py               Shared-scale transform and RGB example panels
    distributions.py            Distributions, band effects and weights
    spectra.py                  Mean spectra, radial profiles, spatial effects
    classification.py          Feature/classifier comparisons and confusion plots
    sampling.py                Synthetic FIR, downsampling and aliasing
    noise.py                   Residual examples, noise level, autocorrelation, effects
  experiments/
    cifake_analysis.py          Local CIFAKE orchestration and CLI
    rajuface_analysis.py        Streamed exploratory analysis and CLI
    feature_comparison.py      JPEG-to-features-to-logistic orchestration and CLI
    classifier_comparison.py   Cached-features-to-classifiers orchestration and CLI
    noise_residual.py          RGB-to-noise-features, joined spectral + noise models, CLI
  utils/
    cli.py                      Positive-integer argument validators
    io.py                       Ordered serialization, NPZ loading, staged copying
```

Each package has an `__init__.py`. The root also retains `demo.py`,
`requirements.txt`, `tests/`, `docs/`, `pages/`, `_includes/`, `_sass/`,
`index.md`, and `_config.yml`. Local `datasets/`, `outputs/`, and `tmp/` stay ignored.

## Dependency direction and execution

```text
CLI -> experiment orchestration
         |-> data -> shared preprocessing / class convention
         |-> features -> mathematical transforms
         |-> models -> feature registry + evaluation
         |-> visualization -> features / statistics / example loader
         |-> artifact I/O
```

Core packages never import experiments. Experiments never import one another.
Features depend only on their own package and numerical libraries; they do not
load data, train models, plot, parse arguments, or write artifacts. Models do not
import datasets, plotting, or CLI code. The classifier workflow loads NPZ arrays
directly and never decodes an image. The RGB example plot delegates record
selection and decoding to the parquet data module.

CIFAKE validates folders, selects each balanced split deterministically, extracts
CSV rows, summarizes training features, plots, then publishes a completed stage.
RajuFace resolves the Hub revision and schema before bounded encoded-row sampling,
then publishes its stage by rename. Feature comparison orchestrates JPEG loading,
all stored features, training summaries, distinct logistic fits, plots, and exports.
Classifier comparison assembles cached matrices, runs the six grid searches,
plots, and saves metrics and metadata. Noise residual decodes the same seeded
images in RGB, extracts the noise groups, joins them to the feature comparison's
spectral NPZ by record ID (rejecting mismatched records), runs LR / RBF SVM
searches, and saves metrics, paired McNemar tests, figures, and metadata.

## Feature contracts

`features.band_features.FEATURE_COLUMNS` defines the eleven band names once;
`features.registry` exposes that schema with all group definitions. `GROUPS`
describes stored arrays; `EVAL_GROUPS` describes report order and includes derived
groups. They have different purposes and deliberately remain distinct.

| Identifier | Width at 256 x 256 | Assembly |
| --- | ---: | --- |
| `fft`, `dct`, `dwt` | 3, 3, 5 | Original band column subsets |
| `band` | 11 | Fixed feature-name order |
| `radial` | 127 | Unwindowed log ring power |
| `radial_hann` | 127 | Unit-power Hann-windowed log ring power |
| `dct_blocks` | 1024 | Row-major 8 x 8 coefficient-block averages |
| `grid` | 32 | Tile row, tile column, FFT high ratio, DWT level-1 ratio |
| `combined` | 1194 | `band`, **unwindowed `radial`**, `dct_blocks`, `grid` |
| `radial_shape` | 127 | `radial_hann` minus each row's ring mean |
| `radial_level` | 1 | Each row's Hann radial mean |
| `jpeg` | 1 | Luminance table sum cast to float64; missing sentinel -1 |

Native grayscale and feature calculations retain float64 precision. FFT uses
NumPy's unnormalized forward transform; DCT-II is orthonormal; DWT remains db4,
level 2, symmetric extension. Band boundaries, DC removal, zero-energy threshold,
Hann normalization, log floors, and ordering remain in their original functions.

## Model procedures remain distinct

Feature comparison uses `StandardScaler + LogisticRegressionCV` with seven C
values from 1e-4 through 1e2 and five internal folds. The scaler fits the whole
training set before that estimator's internal folds. This pre-existing fit scope
is preserved; it is a methodological limitation, not silently corrected here.

Classifier comparison puts `StandardScaler`, conditional PCA, and the classifier
inside `GridSearchCV`. Its five stratified shuffled folds use seed 42 by default.
Widths **strictly greater than 200** request 100 PCA components. There is no
sample-count clamp: undersized training folds can fail. Search grids, accuracy
selection, refit behavior, score handling, and `n_jobs=-1` are unchanged.

## Configuration and artifact ownership

Only the shared label convention lives in `config.py`. DSP constants stay with
their algorithms, model grids with their estimators, and dataset/output defaults
with the corresponding CLI. Paths are relative to the invocation directory;
run from the repository root. Moving modules does not change path resolution.

`utils.io` writes JSON with indent 2 and a final newline, writes metrics in
first-row dictionary order, loads historical NPZ keys/dtypes without pickle,
and copies completed stages with the original overwrite policy. CIFAKE and
feature comparison retain their temporary prefixes (`task1-`, `task2-`) and copy
policy. RajuFace rejects any existing output directory and renames only a complete
run. Classifier comparison retains its direct-write behavior. These policies are
intentionally different.

Historical output names (`outputs/task3`, `docs/results/task3_*`, figures), metadata
fields, figure titles, and filenames remain compatible. The numbered source
modules have no wrappers. See the [migration guide](refactoring-report.md#migration-guide).

## Extension guidelines

- Add a dataset loader under `data/` with explicit record/label and decoding
  contracts. Reuse preprocessing only when conversion semantics match.
- Add a numerical feature under `features/`, document shape/dtype/normalization,
  and test it on deterministic signals before registering it.
- Add a group in `registry.py`, stating stored versus derived status, feature
  order and dimensionality. Keep existing NPZ keys and `combined` unchanged.
- Add a classifier and its explicit grid in `models/classifiers.py`; use the
  existing search only when its preprocessing/CV semantics are appropriate.
- Add an experiment under `experiments/` to coordinate lower modules. Select a
  new output directory and record configuration without changing old schemas.
- Add a metric in `evaluation/`, specifying positive class, score type, field
  name, and degenerate-label behavior; update only consumers that request it.
- Add a plot under `visualization/`, consuming arrays/statistics and accepting
  an explicit destination. Dataset decoding belongs in `data/`.

No future scientific extensions are implemented by this migration.
