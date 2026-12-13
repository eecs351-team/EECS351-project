# AI-Generated Image Detection Using DSP and Machine Learning

**University of Michigan | EECS 351 | Fall 2026**

Ethan Kocheril, Jiayuan Zhu, Zhirui Wang, Ziyi Xie

[Final report website](https://eecs351-team.github.io/EECS351-project/) ·
[Repository](https://github.com/eecs351-team/EECS351-project) ·
[Team contributions](pages/team.md)

Can interpretable signal-processing features distinguish real photographs from
AI-generated images? We extract frequency and residual statistics, compare
classical classifiers, and combine complementary predictions. Our final model
reaches **83.60% accuracy on 2,000 disjoint holdout faces** from the FFHQ/StyleGAN
dataset. This is a same-dataset result; performance on other generators is unknown.

## Quick demo for grading

**Run `demo/run_demo.py`.** This is the self-contained demonstration included in
the submission. It needs no dataset download, API key, or model checkpoint.

Use Python 3.10+ from the extracted project folder:

```bash
python -m venv .venv
# Windows PowerShell:
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe demo/run_demo.py
```

On macOS/Linux, replace `.venv/Scripts/python.exe` with `.venv/bin/python`.
Dependency installation requires internet; the demo then runs offline, usually
in a few seconds after startup.

Dependencies: **NumPy/SciPy/PyWavelets** for DSP, **Pillow** for image decoding,
**Matplotlib** for plots, **scikit-learn** for classifiers/PCA, and
**datasets/PyArrow** for the full dataset workflows. Versions are specified in
`requirements.txt`; [requirements-tested.txt](requirements-tested.txt) is the
exact Python 3.13 verification environment. Website builds additionally use
Ruby/Bundler and the dependencies in `Gemfile`.

The demo uses **10 included JPEGs: 5 REAL and 5 FAKE**, calls the same feature
functions as the experiments, prints FFT/DCT/DWT and residual measurements, and
saves **`demo/output/demo_output.png`**. Open that image to see example faces,
FFT spectra, spatial residuals, radial spectra, and wavelet noise estimates.
[Demo instructions and expected output](demo/README.md) ·
[Saved example](demo/example_output.png).

The features and plot are computed during the demo. The full-experiment
accuracies printed afterward are **read from saved CSV results**; the demo does
not train a classifier or make per-image REAL/FAKE predictions. The older root
`demo.py` is a separate CIFAKE experiment requiring external data; use
`demo/run_demo.py` for this submission.

## Data included and original sources

**The full datasets are large and are not included in the ZIP.** The submission
includes only the 10 demo faces (about **295 KB total**), their original record
IDs in [sources.csv](demo/sample_faces/sources.csv), and the published result
tables, metadata, and figures. The original JPEG bytes were copied without
re-encoding.

| Dataset and source URL | Original size | How we used it |
| --- | --- | --- |
| [140k Real and Fake Faces / RajuFace](https://huggingface.co/datasets/RajuFace/140k-Real-and-Fake-Faces) | 140,000 images, 256 × 256 | Main classification study and source of the 10 demo samples; REAL images originate from FFHQ, FAKE images from StyleGAN. |
| [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) | 120,000 images, 32 × 32 | Initial FFT/DCT/DWT exploration on 2,000 training images, with 400 test-image feature exports; no classifier trained in this workflow. REAL images originate from CIFAR-10, FAKE images from Stable Diffusion 1.4. |

Labels are **REAL = 0, FAKE = 1**. See the
[FFHQ source attribution and license](https://github.com/NVlabs/ffhq-dataset#licenses)
before reusing the real images. Dataset preparation, the pinned Hugging Face
revision, and required Parquet filenames are in the
[full run guide](docs/reproducibility.md#dataset-preparation).
Full feature caches and fitted model files are not included; full experiments
recompute them from the external data.

## What we implemented

1. **Spectral features:** FFT/DCT/DWT energy ratios, radial FFT spectra,
   log-DCT blocks, and spatial-grid measurements (1,194 original features).
   We separately tested Hann windowing and added 63 directional/radial-shape
   descriptors in the final study (1,257 spectral features).
2. **Residual features:** Gaussian-filter residuals with level, correlation,
   spatial, brightness, and color descriptors (53 original features), extended
   with 56 multiscale descriptors (109 residual features).
3. **Models:** six conventional classifier comparisons, spectral/residual
   fusion, block-aware scaling/PCA and parameter searches, then three RBF SVMs
   combined with out-of-fold (OOF) stacking:

```text
Native 256 × 256 face → matching grayscale and RGB
  ├─ Original spectral features → scaling + PCA → spectral RBF SVM
  ├─ Original residual features → scaling       → residual RBF SVM
  └─ Rich spectral + residual features → block preprocessing → rich RBF SVM
               Three OOF decision scores → logistic meta-model → REAL / FAKE
```

All final feature/model choices use training cross-validation. The final study
uses 10,000 balanced training images, 2,000 previously inspected reference
images, and 2,000 additional holdout images disjoint from the reference set.
The holdout comes from the same dataset/test shard and is excluded from selection.

## DSP course tools and tools beyond the course

| Tool | Concrete use and evidence |
| --- | --- |
| **Course: processing signals in a different basis** | Express images in Fourier, cosine, and wavelet bases; [FFT](pages/methods/fft.md), [DCT](pages/methods/dct.md), [DWT](pages/methods/dwt.md), `src/features/transforms.py`. |
| **Course: frequency-domain analysis** | Non-DC band energies, radial profiles, directional descriptors, and Hann-window diagnostics; [spectral results](pages/results/index.md#dsp-feature-comparison), `src/features/spectral.py`. |
| **Course: linear filtering and convolution** | Gaussian smoothing and residual extraction; a window-designed FIR low-pass and its frequency response; [filtering method](pages/methods/filtering-sampling.md), `src/features/noise.py`. |
| **Course: sampling, Nyquist frequency, and aliasing** | A synthetic two-frequency image is decimated by 2 with/without FIR prefiltering; [sampling results](pages/methods/filtering-sampling.md), `src/visualization/sampling.py`. This is a separate demonstration, not a classifier robustness result. |
| **Beyond-course tools: RBF SVM, PCA, and OOF stacking** | Learn nonlinear class boundaries, reduce spectral dimension, and combine complementary model scores; [classification](pages/classification.md), `src/models/` and `src/experiments/fusion_improvement.py`. |

The first three course topics are used in the detector; sampling is an additional
synthetic demonstration.

## Results, interpretation, and lessons

| Comparison | Record set | Accuracy |
| --- | --- | ---: |
| 11 basic DSP ratios + Logistic Regression | Reference | 55.45% |
| Combined spectral features + Logistic Regression | Reference | 68.20% |
| Combined spectral features + RBF SVM | Reference | 74.20% |
| Original spectral + residual fusion, RBF SVM | Reference | 78.35% |
| Follow-up baseline, reproduced for paired comparison | Disjoint holdout | 78.50% |
| **Final OOF stack** | **Disjoint holdout** | **83.60%** |

Final holdout **ROC AUC = 0.913254**, **F1 = 0.834343**, and **95% Wilson
accuracy interval = 81.91%–85.16%**. The same stack reaches 82.40% on the
reference set. Against the follow-up baseline on identical holdout records,
stacking gains **5.10 percentage points** (102 additional correct predictions).

We learned that broad energy ratios lose useful spectral structure, residual
statistics add complementary information, and nonlinear models can use patterns
that linear boundaries miss. Residuals include edges and texture, so their
predictive value does not establish a sensor-noise mechanism. The exploratory
CIFAKE and face observations also differ: there is no universal high-frequency
rule demonstrated here.

**Limits:** one face dataset/generator family; no established cross-generator,
compression, or resizing robustness. Earlier feature and classifier studies use
different preprocessing/CV procedures, so their progression is not a controlled
single-variable ablation. The reference set informed earlier research; the final
disjoint holdout addresses new records from the same source, not dataset shift.
See the website's [full results and limitations](pages/results/index.md).

## Code and full reproduction

- `demo/`: small offline demonstration, sample images, and provenance.
- `src/`: reusable data, DSP features, models, evaluation, visualization, and
  six executable experiments.
- `docs/results/`, `docs/figures/`: saved scientific evidence.
- `tests/`: synthetic, integration, artifact, and numerical regression checks.
- `index.md`, `pages/`, `_layouts/`, `_includes/`, `_data/`, `_sass/`, `assets/`:
  the Jekyll final-report website.
- `docs/`: full [run guide](docs/reproducibility.md),
  [architecture](docs/architecture.md), experiment guides, and historical reports.

After preparing external data, follow the
[six workflow guides](pages/reproducibility.md#running-the-experiments).
Use fresh output directories. Fusion needs matching spectral exports, seed,
labels, and ordered image records.

```bash
python -m unittest discover -s tests -v
python scripts/sync_site_data.py --check
python scripts/sync_fusion_improvement_data.py --check
```

The [run guide](docs/reproducibility.md#validation) includes the Windows joblib
workaround. To build the website with Ruby/Bundler:

```bash
bundle install
bundle exec jekyll build
python scripts/check_website.py --site _site
```

Final verification (December 13, 2026): **73 tests passed**; the demo ran from an
extracted submission ZIP; all 34 website pages built and passed internal-link
checks. Desktop (1440 px) and mobile (390 px) browser checks passed for the
overview, methods, results, and reproducibility pages, including menus and chart
controls.

## Final submission

Create the submission ZIP with `python scripts/package_submission.py`. It
contains the code, website source, small demo dataset, documentation, and saved
results, with a SHA-256 manifest. Local environments, full datasets, caches,
generated demo outputs, Git history, and previous ZIPs are excluded.

Upload **`submission/EECS351_Final_Submission.zip`** to Canvas. Paste this website
URL into the submission comments:

**https://eecs351-team.github.io/EECS351-project/**

The website is the final report. PDFs and task reports in `docs/` preserve
earlier project stages; the website and final improvement CSVs describe the
completed model.
