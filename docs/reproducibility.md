---
title: Running and validating experiments
---

<span id="running-and-validating-experiments" class="legacy-anchor" aria-hidden="true"></span>

## Installation

Python 3.10+ is supported by the source syntax. Create a virtual environment and
install the existing requirements; no runtime dependencies were added.

```powershell
py -3 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

On macOS/Linux use `python3 -m venv .venv` and `.venv/bin/python`. With an activated
environment, the canonical commands below use `python`. Run at the repository root.

For grading without external data, run **`python demo/run_demo.py`** after
installation. The included 10 faces are sufficient; the older root `demo.py`
requires CIFAKE. [Demo details](https://github.com/eecs351-team/EECS351-project/tree/main/demo).

The scikit-learn requirement is capped below 1.10 because that release changes
the LogisticRegressionCV API used by the historical experiment. The submitted
[tested dependency snapshot](../requirements-tested.txt) records the environment
used for final verification; install it with `python -m pip install -r
requirements-tested.txt` when matching the regression fixtures.

The refactoring baseline used Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1,
PyWavelets 1.10.0, Matplotlib 3.11.2, Pillow 12.3.0, datasets 4.8.5,
PyArrow 26.0.1, scikit-learn 1.9.1, joblib 1.6.0, and huggingface-hub 1.33.0. These are observed
versions, not new dependency constraints. Published face results used NumPy 2.4.6,
SciPy 1.17.1, and PyWavelets 1.9.0; read the stored metadata before comparing runs.

## Dataset preparation

Extract CIFAKE manually into `datasets/CIFAKE/{train,test}/{REAL,FAKE}/`.
Both class folders are mandatory in each split; native images must be 32 x 32.
See the [CIFAKE guide](experiments/cifake_analysis.md).

For face classification, manually place the two original JPEG-containing shards
in `datasets/140k/`:

```text
validation-00000-of-00002.parquet   training source
test-00000-of-00002.parquet         held-out test source
```

The pinned dataset revision used in the reports is
`1f99c8e831601e3a300dd3de670df23384a9be6c`. Download the named shards from the
[pinned dataset file browser](https://huggingface.co/datasets/RajuFace/140k-Real-and-Fake-Faces/tree/1f99c8e831601e3a300dd3de670df23384a9be6c)
and place them directly in `datasets/140k/` using the filenames above. Download
CIFAKE from [its Kaggle source](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images).
Do not merge shards. Full data are omitted from the submission; the 10 demo
JPEGs and their source record IDs are included in `demo/sample_faces/`.
The independent RajuFace exploratory workflow streams through Hugging Face and
records a resolved commit. Its bounded prefix sampling is not globally uniform.

## Canonical entry points

```bash
python -m src.experiments.cifake_analysis --help
python -m src.experiments.rajuface_analysis --help
python -m src.experiments.feature_comparison --help
python -m src.experiments.classifier_comparison --help
python -m src.experiments.noise_residual --help
python -m src.experiments.fusion_improvement --help

python demo.py --output-dir outputs/cifake-demo-new
python -m src.experiments.cifake_analysis --train-per-class 1000 --test-per-class 200 --seed 42 --output-dir outputs/cifake-new
python -m src.experiments.rajuface_analysis --per-class 10 --seed 42 --revision 1f99c8e831601e3a300dd3de670df23384a9be6c --output-dir outputs/rajuface/demo-new
python -m src.experiments.rajuface_analysis --per-class 200 --seed 42 --revision 1f99c8e831601e3a300dd3de670df23384a9be6c --output-dir outputs/rajuface/initial-new

# Historical face configuration: 10,000 train / 2,000 test images total.
python -m src.experiments.feature_comparison --train-per-class 5000 --test-per-class 1000 --seed 42 --output-dir outputs/faces-new
python -m src.experiments.classifier_comparison --features-dir outputs/faces-new/features --seed 42 --output-dir outputs/classifiers-new
python -m src.experiments.noise_residual --spectral-dir outputs/faces-new/features --seed 42 --output-dir outputs/noise-new
python -m src.experiments.fusion_improvement --spectral-dir outputs/faces-new/features --train-per-class 5000 --reference-per-class 1000 --holdout-per-class 1000 --seed 42 --cv-repeats 1 --output-dir outputs/fusion-improvement-new

# Optional existing compression control, kept separate from the historical run.
python -m src.experiments.feature_comparison --recompress-quality 90 --output-dir outputs/faces-q90-new
```

The feature comparison CLI default is **2,500 training images per class**; the
published configuration explicitly requested **5,000**. The default test count
is 1,000 per class, and all six default seeds are 42. CIFAKE defaults to 1,000/200
per class; its demo uses 5/2. RajuFace defaults to 10 per class, buffer 128,
maximum scan 10,000, split `test`, revision `main`. Pin a revision to reproduce data.

Noise-residual fusion depends on matching feature-comparison NPZ exports, not on
a completed classifier-comparison run. Use identical shards, ordered records,
labels, sample counts, and seed. Missing spectral exports permit noise-only
analysis; mismatched exports are rejected.

## Outputs and compatibility

| Workflow | Default output | Artifacts |
| --- | --- | --- |
| CIFAKE | `outputs` (`outputs/demo` for demo) | Split feature CSVs, training summary, 3 figures, metadata |
| RajuFace | `outputs/rajuface/demo` | Selected-split feature/summary CSVs, 2 figures, revision/schema metadata |
| Feature comparison | `outputs/faces` | 12-group metrics, train/test and mean-spectra NPZ, 9 figures, metadata |
| Classifier comparison | `outputs/task3` | 18-row metrics, classifier figure, grids/counts/version metadata |
| Noise residual | `outputs/noise_residual` | 12-row metrics with 95% intervals, paired McNemar tests, noise/correctness NPZ, 5 figures, metadata |
| Fusion improvement | `outputs/fusion_improvement` | Reference/holdout metrics, paired tests, PCA/weight sweeps, selected settings, feature caches, and holdout record IDs |

Recompression skips the JPEG classifier control as before. Feature NPZ keys remain
`records`, `labels`, `table_sums`, `band`, `radial`, `radial_hann`, `dct_blocks`,
`grid`; mean spectra use their original separate keys. Derived groups are assembled
from these arrays. See [feature contracts](architecture.md#feature-contracts).

Always choose fresh outputs to preserve previous research. RajuFace refuses to
overwrite; the other workflows retain their existing overwrite behavior. Never
point runs at `docs/results` or `docs/figures`.

## Validation

```bash
python -m unittest discover -s tests -v
```

The suite includes transform, advanced-feature, residual, fusion, model,
artifact, and website-data checks. Counts below describe historical refactoring
runs, rather than the final suite.

Tests use local synthetic images, small parquet files, and mocked HF streams;
they do not download data. They cover all six classifiers and three feature sets,
including PCA, as well as the feature-export-to-classifier boundary. Frozen
pre-refactoring numerical/contract fixtures are in `tests/regression/fixtures/`.
Transform/feature tolerances are 1e-12 for float64 roundoff; matrix order, dtypes,
NPZ keys, predictions, configurations, and historical evidence are checked exactly
where appropriate. Synthetic model baselines were captured in the environment
listed above; dependency changes can legitimately alter fitted results/defaults.

On this Windows machine, joblib's resource tracker cannot encode the Unicode user
temp path using its ASCII protocol. The initial unchanged suite ran 37 tests with
one environment error. The following **test-process environment workaround** made
all 37 pass, and is used for matched before/after validation:

```powershell
$env:LOKY_MAX_CPU_COUNT = '1'
.venv/Scripts/python.exe -m unittest discover -s tests -v
Remove-Item Env:LOKY_MAX_CPU_COUNT
```

This limits available worker CPUs; it does not edit `GridSearchCV(n_jobs=-1)`,
folds, grids, algorithms, or production defaults. On unaffected hosts, the ordinary
test command needs no workaround.

Full before/after classifier runs and a second 52-test run also passed with
unchanged production parallelism using an ASCII joblib temp path. A temporary
drive alias pointed to the repository's ignored `tmp/` directory; it was removed
after validation. The parallel suite passed in 55.906 seconds. To reproduce this
Windows environment workaround, choose an unused drive letter (Q: below):

```powershell
if ([Environment]::GetLogicalDrives() -contains 'Q:\') {
    throw 'Choose an unused drive letter before continuing.'
}
New-Item -ItemType Directory -Path tmp -Force | Out-Null
& "$env:SystemRoot\System32\subst.exe" Q: (Resolve-Path tmp).Path
if ($LASTEXITCODE -ne 0) { throw 'Could not create the temporary drive alias.' }
$previousJoblibTemp = $env:JOBLIB_TEMP_FOLDER
try {
    $env:JOBLIB_TEMP_FOLDER = 'Q:\joblib'
    .venv/Scripts/python.exe -m unittest discover -s tests -v
} finally {
    $env:JOBLIB_TEMP_FOLDER = $previousJoblibTemp
    & "$env:SystemRoot\System32\subst.exe" Q: /D
}
```

This changes the test-process environment and an explicitly temporary alias;
all files remain within the workspace. Neither the library nor model code is
patched. Use this option in a fresh shell without the one-CPU workaround above.

Compare arrays, row/column ordering, selected models, metrics, confusion counts,
and rendered plot content under identical data, seed, and dependency versions.
Compare timing, temporary/absolute paths, and version provenance separately.
Full-run validation outcomes and unavailable checks are recorded in the
[engineering report](refactoring-report.md#validation-report).

## Website validation

Every page uses the local research shell configured in `_config.yml`. No remote
theme is needed. See [website maintenance](website-maintenance.md).
For an optional local preview, install Ruby and Bundler. The root `Gemfile`
contains:

```ruby
source "https://rubygems.org"

gem "github-pages", "= 232", group: :jekyll_plugins
gem "webrick", "~> 1.8"
gem "rake", "~> 13.0"
```

GitHub Pages lists bundle 232 and Jekyll 3.10.0 in its
[published dependency versions](https://pages.github.com/versions/). This
development-only bundle does not change the Python experiment requirements.
Windows native gems also require the RubyInstaller MSYS2 development tools.
The existing GitHub Pages-compatible Gemfile is retained, including its Rake
development dependency; the site loads no theme assets or theme layouts.

From the repository root, run:

```bash
python scripts/sync_site_data.py --check
python scripts/sync_fusion_improvement_data.py --check
bundle install
bundle exec jekyll build
python scripts/check_website.py --site _site
bundle exec jekyll serve
```

Preview `http://localhost:4000/EECS351-project/`. Keep the configured base URL
when checking navigation and assets. See GitHub's
[local testing guide](https://docs.github.com/en/pages/setting-up-a-github-pages-site-with-jekyll/testing-your-github-pages-site-locally-with-jekyll).
Local builds do not publish the site.

## Methodological limits retained

The feature comparison scaler fits before its estimator's internal CV, whereas
classifier comparison fits preprocessing inside folds. PCA does not adapt its
100-component target to small samples. KNN's grid includes k=135 and can exceed
small fold sizes. Test-shard results have already informed research discussion;
an independent final evaluation set remains future work. None of these scientific
or methodological issues is changed by the architecture refactoring.
