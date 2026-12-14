---
title: Reproducibility
layout: research_page
nav_section: reproducibility
description: "Prepare the data, run six existing workflows, and inspect the original evidence."
---
<span id="reproducibility" class="legacy-anchor" aria-hidden="true"></span>

## Quick offline demo for grading
{: #quick-demo }

The submission ZIP includes `demo/run_demo.py` and **10 sample JPEG faces
(5 REAL + 5 FAKE, about 295 KB)**. After installing the requirements, run from
the extracted project folder:

```bash
python -m pip install -r requirements.txt
python demo/run_demo.py
```

The demo computes the project's FFT/DCT/DWT and residual features, prints a
feature table, and saves `demo/output/demo_output.png`. Open the PNG to see the
image, spectrum, residual, and feature comparisons. No full dataset download,
API key, or model checkpoint is needed. Installation needs internet; execution
uses local files only.

Accuracies printed afterward come from the saved full-run CSVs; they are not
new predictions on the 10 samples. The demo does not train a model.
[Demo source, instructions, sample provenance, and saved preview](https://github.com/eecs351-team/EECS351-project/tree/main/demo).
The older root `demo.py` requires external CIFAKE data and is a different entry point.

The full 140,000-image face dataset and 120,000-image CIFAKE dataset are omitted
from the submission because of their size. Full experiments require the original
data linked on the [Datasets page](datasets.md); saved result tables, figures,
metadata, and the small demo dataset are included.

## Environment setup

Use Python 3.10+ and the repository's existing requirements. Create and activate
a virtual environment before installing dependencies:

```bash
python -m venv .venv
# Activate .venv for your shell, then:
python -m pip install -r requirements.txt
```

[Platform-specific setup and observed versions](../docs/reproducibility.md#installation)
include the Windows joblib workaround.

## Dataset preparation

<span id="140k-real-and-fake-faces-main-dataset" class="legacy-anchor" aria-hidden="true"></span>
<span id="cifake-method-check" class="legacy-anchor" aria-hidden="true"></span>
CIFAKE needs extracted REAL/FAKE folders; face classification needs the two pinned
Parquet shards. RajuFace exploration streams from Hugging Face.
[Download paths, revisions, and preparation instructions](../docs/reproducibility.md#dataset-preparation)
are maintained in the run guide.

<h2 id="running-the-experiments">{% include icon.html name="terminal" %} Running the experiments</h2>

Run from the repository root with fresh
output directories. Each guide provides the full command and artifact contract.

<div class="table-scroll" tabindex="0" role="region" aria-label="Six experiment workflows and their prerequisites" markdown="block">

| Workflow | Input / prerequisite | Guide |
| --- | --- | --- |
| CIFAKE DSP analysis | Local CIFAKE images | [Run CIFAKE](../docs/experiments/cifake_analysis.md) |
| RajuFace exploration | Network access; pinned dataset revision | [Run streaming analysis](../docs/experiments/rajuface_analysis.md) |
| Spectral feature comparison | Local face Parquet shards | [Export and compare features](../docs/experiments/feature_comparison.md) |
| Classifier comparison | Matching feature-comparison NPZ exports | [Compare six classifiers](../docs/experiments/classifier_comparison.md) |
| Noise residuals and fusion | Face shards plus matching spectral exports for fusion | [Run residual analysis](../docs/experiments/noise_residual.md) |
| Fusion improvement search | Cached spectral NPZ plus face shards | [Compare PCA, block weights, richer features, and OOF stacking](../docs/experiments/fusion_improvement.md) |

</div>

**Fusion requires matching feature-comparison exports; classifier comparison
need not run first.** Missing spectral exports allow noise-only analysis.
Counts, seed, labels, and ordered image records must match for fusion.

<span id="configuration-and-outputs" class="legacy-anchor" aria-hidden="true"></span>
[All commands and output schemas](../docs/reproducibility.md#canonical-entry-points)
remain in the comprehensive guide.

<span id="code" class="legacy-anchor" aria-hidden="true"></span>
<h2 id="software-architecture">{% include icon.html name="folder-tree" %} Software architecture</h2>

Reusable data, feature, model,
evaluation, and visualization modules support the six experiment entry points.
[Package structure and extension guide](../docs/architecture.md).

<h2 id="testing-and-validation">{% include icon.html name="shield-check" %} Testing and validation</h2>

The suite covers synthetic DSP and residual checks, model and export integration,
website data consistency, and frozen numerical regressions.

```bash
python -m unittest discover -s tests -v
```

[Validation procedures](../docs/reproducibility.md#validation) explain fixtures,
dependency differences, and platform workarounds. The
[engineering report](../docs/refactoring-report.md#validation-report) retains
its original dated validation results.

<h2 id="raw-experimental-records">{% include icon.html name="file-text" %} Raw experimental records</h2>

[Original metrics, metadata, paired tests, and figures](results/index.md#experimental-records)
are preserved with the research.

<span id="technical-documentation" class="legacy-anchor" aria-hidden="true"></span>
[Search all documentation](../search.md) ·
[Website maintenance and local preview](../docs/website-maintenance.md)
