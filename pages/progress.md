---
title: Project history and final status
layout: technical_page
nav_section: overview
---

<span id="progress" class="legacy-anchor" aria-hidden="true"></span>

The submitted project is complete within the scope below. The website is the
final report; earlier PDFs and task reports document intermediate stages.
{: .lead }

## Completed work

| Stage | Outcome |
| --- | --- |
| Dataset selection | GenImage was dropped after archive problems. CIFAKE became a 32 × 32 method check; FFHQ/StyleGAN faces became the main 256 × 256 study. |
| Initial DSP exploration | Implemented true 2D FFT, DCT, and two-level DWT; exported class statistics and transform figures for CIFAKE and streamed face samples. |
| Spectral feature comparison | Compared coarse bands, radial spectra, DCT blocks, spatial grids, Hann variants, and a JPEG-table control. |
| Six-classifier comparison | Compared linear and nonlinear models with fold-fitted scaling and conditional PCA. |
| Original residual fusion | Added 53 residual descriptors; spectral + residual RBF SVM reached 78.35% on the 2,000-image reference set. |
| Final fusion improvement | Added directional spectral and multiscale residual descriptors, block-aware tuning, and OOF stacking. |
| Final evaluation | Fixed 2,000 additional records disjoint from the reference set and excluded them from selection. The OOF stack reached 83.60% holdout accuracy; the same model reached 82.40% on the reference set. |
| Submission demonstration | Included an offline feature-extraction demo, 10 sample faces with provenance, and a saved output preview. |

The final study uses **10,000 training / 2,000 reference / 2,000 disjoint holdout
images**, balanced by class. A previously proposed 10,000-image final evaluation
was not performed; the completed final evaluation is the 2,000-image holdout
reported above. It tests new records from the same dataset, not a new generator.

## What changed from the proposal

- **Data:** moved from unavailable GenImage archives to CIFAKE, then to larger
  face images because CIFAKE has limited fine-detail resolution.
- **Features:** replaced coarse summaries alone with spectral shape, spatial
  structure, directional descriptors, and multiscale residual statistics.
- **Boundary effects:** added a separate Hann-window comparison to investigate
  Fourier leakage. The original combined vector retains unwindowed radial FFT.
- **Model:** progressed from linear baselines to nonlinear RBF SVMs and OOF
  stacking, with fold-fitted preprocessing for the classifier/fusion studies.
- **Evaluation:** retained the inspected reference set for comparison and added
  disjoint holdout records for the final same-dataset assessment.

## Lessons and interpretation

Finer spectral structure and residual measurements carry useful, complementary
information in this dataset. Residuals also contain edges, texture, and processing
artifacts, so they do not isolate a camera-noise mechanism. Similar transform
plots and overlapping class statistics motivated numerical classifier evaluation
rather than visual claims alone.

[Results and learning outcomes](results/index.md#what-we-learned) ·
[Course and beyond-course tools](methods/index.md#course-tools) ·
[Run the small demo](reproducibility.md#quick-demo).

## Future work outside the submitted scope

1. **Cross-generator and cross-dataset evaluation:** freeze the model and assess
   images from different generators and photographic sources.
2. **JPEG and resizing robustness:** systematically test compression and
   128 × 128 / 64 × 64 resizing, with and without anti-aliasing. The existing
   JPEG-table control and synthetic sampling demo do not establish robustness.
3. **Feature attribution and controlled ablations:** separate angular from
   multiscale gains and identify which frequencies/residual statistics drive
   each branch, accounting for correlated features.
4. **Stronger selection estimates:** expand the parameter range beyond selected
   grid-edge values and use fully nested evaluation of the stacking procedure.

These are untested extensions, not missing steps needed to reproduce the
submitted result. [Full limitations](results/index.md#limitations) ·
[Team and project resources](team.md#course-deliverables).
