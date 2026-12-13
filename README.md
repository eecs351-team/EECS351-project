# AI-Generated Image Detection Using DSP and Machine Learning

**University of Michigan | EECS 351 | Fall 2026**

Ethan Kocheril, Jiayuan Zhu, Zhirui Wang, Ziyi Xie

[Project website](https://eecs351-team.github.io/EECS351-project/) |
[Team repository](https://github.com/eecs351-team/EECS351-project)

[Overview](#project-overview) | [Datasets](#datasets) | [Methods](#methodology) |
[Results](#results-and-discussion) | [Usage](#usage) | [Limitations](#limitations-and-future-work) |
[Team](#team-contributions) | [Website](#github-pages-and-documentation)

## Project Overview

**Can interpretable spectral and noise-residual features distinguish real
photographs from generated images?** We study FFT, DCT, and wavelet representations,
then evaluate classical machine learning on face images.

The best improved configuration is an **OOF stack of spectral, residual, and rich-feature RBF SVMs: 83.60% accuracy, ROC AUC 0.913254, and F1 0.834343 on a 2,000-image disjoint holdout**. The same model reaches 82.40% on the original reference test set. The earlier published fusion baseline reached 78.35%; neither result establishes cross-generator performance.

Six completed workflows cover CIFAKE DSP analysis, streamed RajuFace exploration,
spectral feature comparison, six-classifier comparison, noise-residual fusion, and
the disjoint-holdout fusion-improvement study. The [website](https://eecs351-team.github.io/EECS351-project/)
presents the research; [architecture](docs/architecture.md) and
[reproducibility](docs/reproducibility.md) document the implementation.

## Datasets

| Property | CIFAKE | RajuFace / 140k Real and Fake Faces |
| --- | --- | --- |
| Source | [Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) | [Hugging Face](https://huggingface.co/datasets/RajuFace/140k-Real-and-Fake-Faces) |
| Images | 120,000: 60,000 REAL + 60,000 FAKE | 140,000: 70,000 REAL + 70,000 FAKE |
| Native resolution | 32 × 32 | 256 × 256 |
| REAL source | CIFAR-10 photographs | FFHQ face photographs |
| FAKE source | Stable Diffusion 1.4 | StyleGAN |
| Original splits | Train 100,000; test 20,000 | Train 100,000; validation 20,000; test 20,000 |
| Project role | Exploratory transform analysis | Streaming exploration and local Parquet classification |

RajuFace streaming and local Parquet classification use the same underlying face
dataset through separate workflows. Both datasets use **REAL = 0, FAKE = 1** and
retain native image resolution. Their differences in content, resolution, and
provenance prevent a controlled diffusion-versus-GAN comparison.

See [Datasets](pages/datasets.md) for scope and limitations, and
[dataset preparation](docs/reproducibility.md#dataset-preparation) for pinned
revisions, downloads, and sampling instructions.

## Methodology

```text
Native 256 × 256 face image
  ├─ Spectral features: 1,194 → StandardScaler + PCA → 100 inputs
  └─ Noise-residual features: 53 → StandardScaler   →  53 inputs
                                                   ──────────
                                Concatenate → 153 classifier inputs
                                            → REAL / FAKE prediction
```

- **Spectral representation:** 11 FFT/DCT/DWT band features + 127 unwindowed
  radial FFT values + 1,024 log-DCT values + 32 spatial-grid features = 1,194.
  Hann-windowed radial features are evaluated separately.
- **Residual representation:** 53 descriptors summarize residual level,
  brightness relationships, statistics, autocorrelation, spatial regions, and
  color channels. Gaussian residuals include edges, texture, and processing
  artifacts as well as noise; they do not isolate sensor noise.
- **Fusion and evaluation:** the 1,247 original features become 100 spectral PCA
  components plus all 53 standardized noise features. Classifier and fusion
  comparisons fit preprocessing inside training folds. The earlier feature
  comparison instead fits StandardScaler before LogisticRegressionCV's internal
  folds, without PCA; these procedures are distinct.

Grayscale conversion uses Pillow's 8-bit `L` mode followed by float64 scaling to
[0, 1]. The noise branch also uses matching RGB data. Native dimensions are kept;
Gaussian smoothing is used to compute residuals, rather than replace the input.
See [Methods](pages/methods/index.md) and the
[feature contracts](docs/architecture.md#feature-contracts) for full definitions.

### Connection to EECS 351

The work connects basis representations and frequency analysis to FFT/DCT/DWT,
linear filtering to residual extraction, and statistical features to classical
classification. A separate [synthetic filtering and sampling demonstration](pages/methods/filtering-sampling.md)
illustrates aliasing with and without prefiltering. Formal course-requirement
coverage remains subject to instructor confirmation.

## Results and Discussion

### Experiment 1: CIFAKE

Exploratory analysis used 1,000 REAL + 1,000 FAKE training images and exported
200 + 200 test images, with seed 42. Generated images have higher mean values for
the three highlighted fine-detail ratios, with substantial class overlap.
[CIFAKE observations](pages/results/cifake.md) retain the original figures and
tables; this workflow does not train a classifier.

### Experiment 2: RajuFace

Streaming exploration used a 10-per-class demo followed by a 200-per-class
test-split sample, with seed 42. Those samples overlap. Several fine-detail ratios
show the opposite mean direction from CIFAKE, again with substantial overlap.
See the [RajuFace observations](pages/results/rajuface.md) for the complete record.

### Interpretation

Similar-looking transform plots can contain useful numerical differences, but
visual inspection alone does not establish classification performance or a causal
generator fingerprint. The separate local Parquet studies evaluate richer
features on balanced face training and test samples.

### Face feature and classifier comparisons

The stored face studies use **10,000 training images and 2,000 test images**,
balanced by class, at native 256 × 256 resolution with seed 42. The fusion study
compares the following representations on the same test images:

| Classifier | Spectral only | Noise only | Spectral + noise |
| --- | ---: | ---: | ---: |
| Logistic Regression | 68.80% | 66.40% | 72.15% |
| RBF SVM | 74.20% | 76.70% | **78.35%** |

The best fusion model has a **95% Wilson accuracy interval of 76.5–80.1%** and
confusion counts TN=777, FP=223, FN=210, TP=790. Compared with spectral-only RBF SVM,
fusion gains **4.15 percentage points**: 129 images are correct only with spectral
features and 212 only with fusion, for 83 net additional correct predictions.
The stored exact two-sided McNemar p-value is **8.1464 × 10⁻⁶**.

[Results](pages/results/index.md) contains the full feature, six-classifier,
residual, fusion, and paired comparisons. Authoritative records are
[feature metrics](docs/results/faces_metrics.csv),
[classifier metrics](docs/results/task3_metrics.csv),
[noise/fusion metrics](docs/results/noise_metrics.csv), and
[paired tests](docs/results/noise_paired_tests.csv), with corresponding metadata.
Historical figures and reports remain available unchanged.

## Installation

Use **Python 3.10+** and the existing [requirements](requirements.txt). From the
repository root in Windows PowerShell:

```powershell
py -3 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

On macOS/Linux, use `python3 -m venv .venv` and `.venv/bin/python` for commands.
Follow [dataset preparation](docs/reproducibility.md#dataset-preparation) before
running experiments. CIFAKE folders and face Parquet shards require local
preparation; RajuFace exploration streams from Hugging Face. Observed versions
and the Windows joblib workaround are in the
[environment guide](docs/reproducibility.md#installation).

## Usage

**Quick demo (no download, about 2 s):** `python demo/run_demo.py` runs our spectral
and noise-residual features on 10 sample faces, then prints the full-run results.
See [demo/README.md](demo/README.md).

Run from the repository root and choose fresh output directories to preserve
published results. The six semantic entry points are:

| Workflow | Python module | Guide |
| --- | --- | --- |
| CIFAKE DSP analysis | `src.experiments.cifake_analysis` | [CIFAKE](docs/experiments/cifake_analysis.md) |
| RajuFace streaming exploration | `src.experiments.rajuface_analysis` | [Streaming analysis](docs/experiments/rajuface_analysis.md) |
| Spectral feature comparison | `src.experiments.feature_comparison` | [Feature exports and models](docs/experiments/feature_comparison.md) |
| Six-classifier comparison | `src.experiments.classifier_comparison` | [Classifier search](docs/experiments/classifier_comparison.md) |
| Noise residuals and fusion | `src.experiments.noise_residual` | [Residual and fusion study](docs/experiments/noise_residual.md) |
| Fusion improvement | `src.experiments.fusion_improvement` | [Disjoint holdout and OOF stacking](docs/experiments/fusion_improvement.md) |

For example, after preparing the face Parquet shards:

```powershell
# Export spectral features using the historical sample counts
.venv/Scripts/python.exe -m src.experiments.feature_comparison --train-per-class 5000 --test-per-class 1000 --seed 42 --output-dir outputs/faces-new

# Join matching spectral exports with noise-residual features
.venv/Scripts/python.exe -m src.experiments.noise_residual --spectral-dir outputs/faces-new/features --seed 42 --output-dir outputs/noise-new

# Compare block-aware tuning, richer features, and OOF stacking
.venv/Scripts/python.exe -m src.experiments.fusion_improvement --spectral-dir outputs/faces-new/features --output-dir outputs/fusion-improvement

# Run the existing offline test suite
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Fusion requires matching feature-comparison exports; classifier comparison need
not run first. Without spectral exports, the residual workflow can run noise-only
analysis. Counts, seed, labels, and ordered image records must match for fusion.
Every entry point supports `--help`. Complete commands, defaults, artifact
contracts, and validation procedures stay in the
[reproducibility guide](docs/reproducibility.md).

## Project Structure

```text
src/
  data/                  Dataset loading, sampling, and preprocessing
  features/              Transforms, spectral/residual features, registry
  models/                Logistic CV and fold-fitted classifier searches
  evaluation/            Metrics, Wilson intervals, paired tests
  visualization/         Scientific figure generation
  experiments/           Six executable experiment workflows
  utils/                 CLI and artifact utilities
tests/                   Scientific, integration, and regression checks
docs/
  architecture.md        Package responsibilities and feature contracts
  reproducibility.md     Setup, commands, versions, artifact contracts
  experiments/           Workflow-specific guides
  figures/, results/     Original scientific evidence
  *.pdf                  Original course reports
index.md, pages/          Research presentation and technical pages
_layouts/, _includes/    Shared Jekyll shell and components
_sass/, assets/          Styles, local SVG icons, charts, and search
_data/research.json       Generated canonical website data
_data/fusion_improvement.json  Generated disjoint-holdout fusion data
_data/team.yml            Public contribution descriptions and evidence
scripts/                  Data synchronization and website checks
datasets/, outputs/, tmp/ Local data, runs, and verification files (ignored)
```

See [architecture](docs/architecture.md) for module responsibilities and extension
guidance, and the [engineering report](docs/refactoring-report.md) for the dated
migration and validation record.

## Limitations and Future Work

- Face classification covers one dataset and one generator family. Cross-dataset,
  unseen-generator, resizing, and compression robustness remain unestablished.
- The test set has informed repeated research decisions and is not an untouched
  final holdout. Paired significance does not account for dataset shift or the
  multiple comparisons examined.
- Handcrafted features can reflect content, compression, alignment, and processing
  differences. Residual measurements do not establish a sensor-noise mechanism.
- CIFAKE's 32 × 32 resolution limits fine-detail analysis; streamed RajuFace
  sampling can reflect source ordering. Neither exploratory workflow establishes
  cross-generator classification accuracy.
- Feature-comparison and classifier/fusion procedures use different scaler/CV
  scopes. Their historical progression is not a controlled ablation. The best
  fusion SVM selects C=100, at the edge of its tested grid.

[Project history](pages/progress.md) records planned independent evaluation.

## Team Contributions

The [Team page](pages/team.md) presents all four members' contributions from the
single maintained source, [_data/team.yml](_data/team.yml). Descriptions combine
repository evidence, documented assignments, and contributor-confirmed work,
including Ziyi Xie's early DSP implementation, Python architecture refactoring,
and Michigan-inspired website development. Jiayuan Zhu retains credit for the
initial website. Detailed evidence stays in the data; summaries remain available
for team review. Git activity does not capture all collaborative or offline work.

## GitHub Pages and Documentation

The website uses one local Michigan-inspired **Jekyll, Liquid, SCSS, and vanilla
JavaScript** shell. Six primary sections—Overview, Datasets, Methods, Results,
Reproducibility, and Team—share navigation, typography, and a compact footer with
the technical guides and historical reports. Wide figures retain full-resolution
links; detailed tables and diagnostics use accessible disclosure sections.
The local Lucide SVG subset includes its [license notices](assets/icons/LICENSE.txt)
and [source revision](assets/icons/NOTICE.txt).

Published CSV/JSON files in `docs/results/` are authoritative.
`scripts/sync_site_data.py` generates `_data/research.json`; `scripts/sync_fusion_improvement_data.py` generates `_data/fusion_improvement.json` for the improved fusion results. Do not hand-edit generated values. The website is a student course
project. This repository does not provide an interactive detector or inference
service.

With Ruby/Bundler installed, use the existing GitHub Pages-compatible Gemfile:

```bash
python scripts/sync_site_data.py --check
python scripts/sync_fusion_improvement_data.py --check
bundle install
bundle exec jekyll build
python scripts/check_website.py --site _site
bundle exec jekyll serve
```

Preview `http://localhost:4000/EECS351-project/`. Keep
`baseurl: /EECS351-project` and the shared URL helpers.
The [maintenance guide](docs/website-maintenance.md) documents content ownership,
components, icons, search, contributor data, accessibility, and website checks.

## References

- J. J. Bird and A. Lotfi, *CIFAKE: Image Classification and Explainable
  Identification of AI-Generated Synthetic Images*, 2023.
  [Paper](https://arxiv.org/abs/2303.14126); dataset linked above.
- A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009.
  [CIFAR-10 source and report](https://www.cs.toronto.edu/~kriz/cifar.html).
- RajuFace, *140k Real and Fake Faces*.
  [Dataset card and source attribution](https://huggingface.co/datasets/RajuFace/140k-Real-and-Fake-Faces).

See [References](pages/references.md) for the complete research bibliography.
