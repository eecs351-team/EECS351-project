---
title: Engineering and migration report
---

<span id="engineering-and-migration-report" class="legacy-anchor" aria-hidden="true"></span>

Updated December 1, 2026. Original baseline: `37c0d02ab6c86ff50709ca88b750e135f4d3ed2c`.

## Executive summary

All four workflows now use semantic modules under `src.experiments`. Dataset
access, mathematical transforms and features, model definitions, the two distinct
training procedures, evaluation, plotting, and artifacts have explicit homes.
Cross-experiment imports and numbered source wrappers are removed. The code
remains functional Python with the same runtime dependencies.

DSP formulas, precision, resolution, sampling, feature definitions/order, seeds,
folds, grids, PCA, six classifiers, metrics, and visual content are preserved.
Historical CSV/JSON/figures/PDF evidence is byte-identical. Module/import naming
is the intentional interface change; CLI flags/defaults and saved artifacts
remain compatible.

The initial tree was clean. No collaborator changes, published results, remote
settings or shared history were overwritten. No commit, push or deployment was
performed. Verification outputs/source snapshots are under ignored `tmp/`; small
regression fixtures are under `tests/regression/fixtures/`.

## Audit and implementation decisions

The original eleven source modules mixed orchestration, fitting, statistics,
plots and file management. Classifier comparison imported feature assembly from
feature comparison; streamed analysis imported CLI validation from CIFAKE.
Both upward dependencies have been removed.

The incremental sequence was: inspect source/tests/contracts/dependencies; run
the baseline; capture deterministic outputs; extract reusable functions; migrate
entry points and tests; compare behavior; update docs and check website links.
Forty extracted numerical, data, statistical, registry, model-construction and
plot function bodies match the original AST exactly, excluding docstrings.
Equivalent shared grayscale conversion, metric aggregation, artifact helpers
and delegated RGB decoding are covered by behavioral comparisons.

Only shared labels belong in `config.py`. Scientific constants stay near their
algorithms, and experiment-specific split aggregation/publication order remain
in orchestration. No common dataset superclass or dynamic plugin system was needed.

## Final repository structure

```text
src/
  __init__.py, config.py
  data/
    __init__.py, cifake.py, face_parquet.py, preprocessing.py, rajuface_stream.py
  features/
    __init__.py, band_features.py, registry.py, spectral.py, transforms.py
  models/
    __init__.py, classifiers.py, logistic.py, model_selection.py
  evaluation/
    __init__.py, metrics.py, statistics.py
  visualization/
    __init__.py, classification.py, distributions.py, sampling.py, spectra.py, transforms.py
  experiments/
    __init__.py, cifake_analysis.py, rajuface_analysis.py,
    feature_comparison.py, classifier_comparison.py
  utils/
    __init__.py, cli.py, io.py
tests/
  test_cifake_analysis.py, test_rajuface_analysis.py
  test_feature_comparison.py, test_classifier_comparison.py
  test_architecture.py, test_model_contracts.py, test_artifacts.py
  regression/
    __init__.py, test_numerical_contracts.py
    fixtures/
      README.md, contracts.json, numerical.npz, predictions.npz
      legacy_contract.json, legacy_train_features.npz, legacy_test_features.npz
docs/
  architecture.md, reproducibility.md, refactoring-report.md
  experiments/
    cifake_analysis.md, rajuface_analysis.md, feature_comparison.md, classifier_comparison.md
  task1.md, task2.md, task3.md, rajuface.md  original URLs retained
  figures/, results/, *.pdf                historical evidence retained
demo.py, requirements.txt, README.md
pages/, _includes/, _sass/, index.md, _config.yml  existing website
datasets/, outputs/, tmp/                       local and ignored
```

There are 33 source Python files including package initializers. The
[architecture guide](architecture.md) explains every package and module. Root
example PNGs and all course/team records are retained.

## Module migration table

| Original | Destination | Responsibility | Status |
| --- | --- | --- | --- |
| `src/task1.py` | `src/experiments/cifake_analysis.py` | CIFAKE orchestration/CLI | Migrated; no wrapper |
| `src/rajuface.py` | `src/experiments/rajuface_analysis.py` | Streamed analysis orchestration/CLI | Migrated; no wrapper |
| `src/task2.py` | `src/experiments/feature_comparison.py` | Face feature evaluation orchestration/CLI | Migrated; no wrapper |
| `src/task3.py` | `src/experiments/classifier_comparison.py` | Cached-feature comparison orchestration/CLI | Migrated; no wrapper |
| `src/dataset.py` | `src/data/cifake.py`, `preprocessing.py`, `src/config.py` | File validation, sampling, grayscale, labels | Split |
| `src/rajuface_dataset.py` | `src/data/rajuface_stream.py` | Schema/revision checks and bounded streams | Migrated |
| `src/faces.py` | `src/data/face_parquet.py` | JPEG/parquet decode, tables, selection | Migrated; RGB selection delegated here |
| `src/dsp_features.py` | `src/features/transforms.py`, `band_features.py` | Mathematical transforms and eleven features | Split |
| `src/spectral.py` | `src/features/spectral.py` | Extended spectral/grid features | Migrated |
| Definitions/assembly in `src/task2.py` | `src/features/registry.py` | Stored/evaluation groups and matrices | Extracted |
| Logistic fitting in `src/task2.py` | `src/models/logistic.py` | Original LogisticRegressionCV fit scope | Extracted |
| Classifiers/search in `src/task3.py` | `src/models/classifiers.py`, `model_selection.py` | Six grids, fold pipelines, PCA/fitting | Split |
| Metric fields/scores in both model experiments | `src/evaluation/metrics.py` | Matching metric aggregation/FAKE scores | Consolidated |
| Statistics in `analysis.py`, `face_analysis.py`, `task2.py` | `src/evaluation/statistics.py` | Sample std, effect sizes, JPEG summaries | Consolidated |
| Plots in `analysis.py`, `face_analysis.py` | `src/visualization/` | Transform, distribution, spectrum, model and sampling plots | Split by purpose |
| Argument types in `task1.py`, `task2.py` | `src/utils/cli.py` | Validators with original error messages | Extracted |
| Repeated serialization/publication and NPZ reading | `src/utils/io.py` | JSON/CSV/provenance/NPZ/staged copy | Extracted |
| `tests/test_task1.py` | `tests/test_cifake_analysis.py` | Original DSP/CIFAKE tests | Renamed |
| `tests/test_rajuface.py` | `tests/test_rajuface_analysis.py` | Original native/stream/export tests | Renamed |
| `tests/test_task2.py` | `tests/test_feature_comparison.py` | Original spectral/parquet/integration tests | Renamed and extended |
| `tests/test_task3.py` | `tests/test_classifier_comparison.py` | Original six-classifier tests | Renamed |

## Engineering improvements

- Separation/cohesion: numerical features are independent of datasets, models,
  plots, CLI and files. Models need neither dataset loaders nor plots.
- Dependency direction: reusable packages never import experiments; experiments
  never import each other. AST graph checks enforce this and detect cycles.
- Single definitions: feature assembly, labels, matching grayscale conversion,
  metrics, CLI types and artifact I/O no longer have parallel implementations.
- Readability: docstrings describe numerical shapes, precision, normalization,
  ordering and error cases. The two scientifically distinct fit procedures remain
  explicit rather than being merged behind a generic trainer.
- Testability/reproducibility: deterministic fixtures supplement repeated-run
  tests; setup, defaults, versions, schemas and overwrite policies are documented.
- Naming/extensibility: active modules describe responsibility. Historical
  `task1-`/`task2-` staging prefixes, `outputs/task3`, numbered artifact names and
  one original plot title remain deliberate compatibility exceptions.

## Validation report

| Check | Outcome |
| --- | --- |
| Initial ordinary baseline | 37 tests: 36 passed, 1 environmental joblib Unicode temp-path error |
| Baseline with `LOKY_MAX_CPU_COUNT=1` | 37/37 passed, 119.828 s |
| Final suite with matching environment | 52/52 passed, 129.038 s |
| Final suite with production parallelism | 52/52 passed, 55.906 s, using an ASCII temp alias with `n_jobs=-1` unchanged |
| Original assertions | All 153 preserved, checked as AST multisets |
| New tests | 15 methods: 5 numerical/legacy NPZ, 3 architecture/CLI, 5 model/metrics, 2 artifact |
| Extended integration | Export-to-classifier boundary, frozen original metrics/metadata, predictions/probabilities, recompression |
| Extracted computation | 40 original function bodies unchanged, excluding docstrings |
| Numerical outputs | Frozen 32 x 32 FFT/DCT/DWT, band values at 32/256, extended vectors, shapes/dtypes; float64 tolerance 1e-12 |
| Feature matrices | Exact twelve-group column/concatenation order; combined width 1194 and original radial |
| Models | Six estimator/grid snapshots, CV, PCA at widths 11/200/201/1194, undersized-input error |
| Inference/evaluation | Frozen logistic predictions exact, probabilities within 1e-12; probability/margin branches, confusion counts and zero division |
| CLI | All four `--help` commands pass; every `add_argument` AST preserves flags/types/defaults/help |
| Historical NPZ | Six-row extracts from both pre-existing archives retain keys, values, dtypes and widths |
| Published evidence | SHA-256 of original tracked figures/results/PDF/root PNG files unchanged |
| CIFAKE configured local run | Original/migrated 1000/class train, 200/class test, seed 42: CSV/JSON equal and all 3 figure pixel arrays equal |
| Offline RajuFace | Original/migrated real HF IterableDataset fixtures: CSV/JSON equal and both figure pixel arrays equal |
| Live RajuFace | Original/migrated pinned Hub revision `1f99c8e831601e3a300dd3de670df23384a9be6c`, 10/class, seed 42, buffer 128: all five artifacts match, including both figure pixel arrays; 21 candidates examined and none skipped |
| Full face feature configuration | Before/after 5000/class train, 1000/class test, seed 42: all NPZ arrays/dtypes/keys, twelve metric rows, metadata, and nine figure pixel arrays equal |
| Full classifier configuration | All 18 original/migrated rows, hyperparameters, CV/train/test metrics, counts, metadata and figure pixels match; only elapsed times and feature-directory paths excluded |
| Full classifier predictions/scores | All 18 selected pipelines refitted once with their selected parameters: all 36,000 test labels match exactly, and continuous FAKE scores match within 1e-12 |
| Internal website links/assets | 150 local targets/assets across 28 Markdown pages resolve, including heading fragments and original technical-page anchors |
| Jekyll build | Passed with GitHub Pages bundle 232, Jekyll 3.10.0, Ruby 3.2.11, and the existing Just the Docs v0.12.0 theme; 27 HTML pages generated |
| Rendered website links/assets | 1,137 internal link/asset references and 205 HTML fragment links checked; zero missing targets; all four original technical URLs contain the migrated commands |
| Browser preview | Home and architecture pages checked at 1440 pixels; classifier page checked at a true 390-pixel mobile viewport, with no horizontal page overflow |

The prediction comparison constructs the original and migrated pipelines with
their already-selected parameters and refits each on the full training matrix,
matching GridSearchCV's refit procedure. It verifies each refit's accuracy and
confusion counts against its full-run row, then compares every test prediction
and continuous score. It does not retune grids or change production settings.

Fixture provenance is recorded in `tests/regression/fixtures/README.md`; see
[reproducibility](reproducibility.md) for the observed dependency versions and
test environment workaround. The ordinary test command still encounters the
pre-existing path issue on this host without environment adjustment; production
`n_jobs=-1` remains unchanged.

The December 1 follow-up completed both previously unavailable checks: live
RajuFace streaming and a rendered Jekyll build. The website was built from an
unchanged copy of its source files under ignored `tmp/`, using portable Ruby,
MSYS2, and the GitHub Pages bundle. Rake satisfies the remote theme's dependency;
the [preview instructions](reproducibility.md#website-validation) include it.
UTF-8 settings, a temporary ASCII drive alias, and explicit compiler paths
resolved this host's native-tool encoding problems. Building from a subdirectory
also avoids the relative-links plugin's drive-root path issue. The alias was
removed after each attempt. Config, theme, templates and styles remain unchanged;
these checks did not deploy the site. Logs, rendered-link results, and browser
screenshots are retained under ignored `tmp/`.

The stored CSVs match every supplied feature/classifier accuracy. Best stored row:
combined RBF SVM, accuracy 0.742, AUC 0.8099620000000001, F1 0.749271137026239,
TN/FP/FN/TP = 713/287/229/771. Historical metadata confirms 10,000 training and
2,000 test images, seed 42. These records are reference evidence, not artificial
targets for fitted models.

The untouched implementation's new full feature run reproduced all twelve
historical accuracies and selected C values. Its radial and combined AUCs are
0.628407 and 0.7521869999999999, about 1e-6 above the stored values. This difference
already occurs before refactoring in the current dependency environment; it is
tracked separately from the matched old/new implementation comparison.

The full historical NPZ archives also match the new exports exactly for all
12,000 records: labels, record IDs, JPEG table sums, and every stored feature value.
The untouched classifier run reproduces all selected hyperparameters and 17 of
18 historical test accuracies. Band RBF SVM changes from 0.565 to 0.5655 (one test
prediction; TP 612 to 613), with train accuracy 0.6023 to 0.6021. Its AUC changes
from 0.604319 to 0.604333. Combined LR/linear SVM/RBF AUCs are respectively
0.7487699999999999, 0.7478 and 0.809957, versus stored values 0.748771, 0.747799
and 0.8099620000000001. The best model's 0.742 accuracy, F1 and confusion counts
are reproduced. These differences already occur in the original implementation;
their exact runtime cause is not fully attributed, and no settings were changed
to force agreement with published values.

## Functional preservation matrix

| Component | Original behavior | New behavior | Validation method | Status |
| --- | --- | --- | --- | --- |
| CIFAKE loader | Native 32 x 32, folder validation, deterministic balanced order, corrupt replacement | Same in `data.cifake` | Original tests, AST, matched 2400-image runs | Verified |
| RajuFace | Resolved revision/schema, bounded encoded buffer, quotas, IDs/generators, fatal stream errors | Same in `data.rajuface_stream` | Original mocks/real IterableDataset, matched offline exports, and pinned live 20-image before/after run | Verified |
| Parquet/JPEG | Native decode, quantization sums, optional recompression, balanced seeded rows | Same in `data.face_parquet` | Original tests, frozen recompression metrics, AST, full exports | Verified |
| Preprocessing | RGB to L, float64 / 255, native-shape rejection | Same shared conversion | Exact gray tests, numerical regressions, matched CSVs | Verified |
| FFT/DCT/DWT | Original normalization, db4 L2 symmetric, DC handled by extractor | Same mathematical functions | AST, frozen arrays, energy/reconstruction checks | Verified |
| Band features | Eleven fixed features, bands/thresholds/order | Same in `band_features` | AST, frozen 32/256 vectors, original tests | Verified |
| Radial/Hann | Original rings, mean removal, unit-power Hann and log floor | Same in `spectral` | AST, grating/leakage tests, frozen vectors | Verified |
| DCT blocks/grid | 1024 block and 32 tile values, original order | Same in `spectral` | AST, frozen values and shape tests | Verified |
| Feature groups | Twelve groups; combined uses original radial | Same registry assembly | Exact frozen matrices/order/dtypes | Verified |
| JPEG control | Table-only predictor; omitted after recompression | Same orchestration | Original and frozen integration | Verified |
| FIR/sampling | Synthetic gratings, 25-tap FIR, reflection, downsample and response | Same demonstration | AST and CIFAKE figure pixel equality | Verified |
| Feature LR | Whole-training scaler then LogisticRegressionCV | Same in `models.logistic` | Config, frozen predictions/probabilities, all twelve full-run metric rows | Verified |
| Six classifiers | Same estimators/grids and probability/margin AUC | Same model layer | Original 18-fit integration, snapshots, score tests and all 18 full-run rows | Verified |
| PCA/search | Width >200, 100 components, 5 shuffled stratified folds, n_jobs=-1 | Same pipeline/search | Original three-set integration, AST, boundary/error checks | Verified |
| Metrics | Accuracy/precision/recall/F1/AUC, labels [0,1], zero_division=0, TN/FP/FN/TP | Shared matching fields | Frozen rows, known-answer fixture, original assertions | Verified |
| Statistics | Sample std/singleton rule, original effect size, JPEG table summaries | Same evaluation functions | AST, original summary tests, matched exports | Verified |
| Visualizations | Same plots, dimensions, scales, labels, colors, representatives, names | Grouped by purpose | AST, valid PNGs; matched CIFAKE/RajuFace, nine face-feature plots and the full classifier plot | Verified |
| CSV/JSON | Same schemas/order/newlines/provenance | Explicit I/O helpers | Frozen metadata/rows, serialization tests, matched trees | Verified |
| NPZ/cache | Same keys, dtypes, arrays and assembly | Same read/write contracts | Historical archive extracts and producer/consumer test | Verified |
| Output policies | CIFAKE/feature completed-stage copy, RajuFace reject+rename, classifier direct write | Same policies/defaults | Original failure/overwrite tests, staged copy, matched analysis | Verified |
| Historical evidence | Published results, plots, reports and examples | Unchanged | SHA-256 for all protected evidence | Verified |
| Website/docs | Jekyll theme/navigation, original technical URLs | Same structure; semantic titles/commands and legacy heading IDs | Jekyll build, rendered link/fragment checks, desktop/mobile browser preview; config/templates/styles unchanged | Verified locally |

## Migration guide

Use an activated environment, or `.venv/Scripts/python.exe` on Windows and
`.venv/bin/python` on macOS/Linux.

| Old command | New command |
| --- | --- |
| `python -m src.task1` | `python -m src.experiments.cifake_analysis` |
| `python -m src.rajuface` | `python -m src.experiments.rajuface_analysis` |
| `python -m src.task2` | `python -m src.experiments.feature_comparison` |
| `python -m src.task3` | `python -m src.experiments.classifier_comparison` |

Append the same flags. `python demo.py` retains CIFAKE's 5/2-per-class defaults.
The [run guide](reproducibility.md#canonical-entry-points) lists all experiments,
setup and historical counts. Tests: `python -m unittest discover -s tests -v`.

| Old import | New import |
| --- | --- |
| `from src.dataset import iter_images` | `from src.data.cifake import iter_images` |
| `from src.dataset import preprocess_image` | `from src.data.preprocessing import preprocess_image` |
| `from src.dataset import LABELS` | `from src.config import LABELS` |
| `from src.rajuface_dataset import open_stream` | `from src.data.rajuface_stream import open_stream` |
| `from src.faces import iter_faces` | `from src.data.face_parquet import iter_faces` |
| `from src.dsp_features import fft_transform` | `from src.features.transforms import fft_transform` |
| `from src.dsp_features import extract_features` | `from src.features.band_features import extract_features` |
| `from src.spectral import radial_spectrum` | `from src.features.spectral import radial_spectrum` |
| `from src.task2 import feature_matrix` | `from src.features.registry import feature_matrix` |
| `from src.task3 import make_search` | `from src.models.model_selection import make_search` |
| `from src.task3 import load_features` | `from src.utils.io import load_features` |

Import workflow `run`/`main` from the matching semantic experiment. Reusable code
belongs in lower packages. Removed modules have no compatibility wrappers.
Existing features/output directories need no migration. Original technical-page
paths and former top-level heading anchors remain; operational guides now live
under `docs/experiments/`. Historical numbered artifacts/course records stay valid.

## Future extension guide

| Addition | Where and how |
| --- | --- |
| Dataset | Add a `data/` loader with labels/shapes/IDs, explicit sampling/failure contracts, and local or mocked fixtures |
| DSP feature | Add a pure numerical function in `features/`, documenting normalization/dtype/shape/edge cases and testing deterministic signals |
| Feature group | Extend the explicit registry with stored/derived status, dimensions and order; preserve existing exports/combined definition |
| Classifier | Add an estimator and explicit grid in `models/classifiers.py`; verify the existing preprocessing/CV is appropriate |
| Experiment | Add a semantic orchestration module with explicit paths, provenance and publication policy, using lower packages |
| Metric | Add in `evaluation/`, specifying positive class, score input, name and degenerate-case policy without altering existing columns |
| Visualization | Add in `visualization/`, consuming arrays/statistics and an explicit destination; keep decoding in `data/` |

See [architecture extensions](architecture.md#extension-guidelines). No new
research features, algorithms, classifiers or placeholder implementations were added.

## Remaining issues and limitations

The following scientific/environmental concerns predate the refactor or describe
explicit validation limits; they were not silently corrected:

- Feature comparison scales before its internal CV; classifier comparison fits
  preprocessing inside folds. Changing the former changes the methodology.
- PCA does not clamp 100 components to sample count. KNN's k=135 can exceed
  small fold sizes. Original failure/warning behavior is retained.
- RajuFace has prefix/order sampling bias. CIFAKE resolution/wavelet boundaries,
  dataset content/compression differences, and one face generator limit inference.
- The discussed test shard has informed research decisions; a final independent
  holdout and broader generator/resizing/compression evaluation remain future work.
- Published runs used different NumPy/SciPy/PyWavelets versions. Compare those
  environmental differences separately from matched old/new implementation runs.
- Joblib's Unicode temp-path issue remains environmental. Initial matched tests
  limited available CPUs; full classifier comparisons and the final parallel
  52-test run passed using an ASCII temp alias. The alias was removed afterward,
  and no production parallel setting or library code was edited.
- Ruby is supplied by a temporary local toolchain on this host. Native compiler
  paths require an ASCII alias here; the site builds and rendered links pass
  with that environment workaround. Live Hub streaming passes a matched
  original/migrated 20-image run at the pinned revision above. Deployment of
  these local changes has not been performed.
- Trained classifiers are not persisted, as before; experiments refit from saved
  features. Model persistence is outside this engineering task.
- Existing broad requirement ranges remain; observed validation versions are
  documented without an unsolicited lockfile.

No architecture decision requires additional approval to use the migrated code.
Research extensions and dependency changes should be reviewed separately.
