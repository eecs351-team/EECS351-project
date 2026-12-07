---
title: Progress
layout: technical_page
nav_section: overview
---

<span id="progress" class="legacy-anchor" aria-hidden="true"></span>

What is done, what changed along the way, and what comes next.
{: .lead }

<!-- Add dates to each milestone as they are confirmed. -->

## Milestones

| Stage | Status | Notes |
| --- | --- | --- |
| Project topic finalized | Done | Detect AI-generated images with Fourier, cosine, and wavelet features and a simple classifier |
| Dataset: GenImage | Dropped | Its split ZIP archive could not be reassembled into a usable file |
| Dataset: CIFAKE | Done | Used to check the feature extraction on small 32x32 images |
| Dataset: 140k Real and Fake Faces | Done | Main dataset: 256x256 real and StyleGAN-generated faces |
| Interpretable DSP extraction | Done | 11 basic energy-share features from the Fast Fourier, Discrete Cosine, and Discrete Wavelet Transforms |
| [Spectral representation comparison](../docs/task2.md) | Done | Basic and finer spectral features; Hann window; see canonical Results |
| [Conventional classifier comparison](../docs/task3.md) | Done | Six-classifier comparison; see canonical Results |
| Final untouched test set | Next | See below |
| Compression and resizing tests | Next | See below |
| [Noise-residual and fusion analysis](../docs/task4.md) | Done | 53 residual descriptors joined to spectral features; see canonical Results for data-driven scores and paired uncertainty |
| [Improved fusion and disjoint holdout](../docs/experiments/fusion_improvement.md) | Done | Block-aware tuning, 63 angular spectral features, 56 multiscale residual features, and OOF stacking reach 83.60% on a disjoint 2,000-image holdout |
| Explaining the model | Next | See below |

## What changed from the proposal

- **Dataset.** GenImage was replaced by CIFAKE, and then by 140k Real and Fake Faces as the main
  dataset. CIFAKE's 32x32 images are too small for fine-detail analysis, so it now serves only as
  a check of the method.
- **Finer features.** Three wide frequency bands per transform turned out to be too coarse. We
  added features that keep the shape of the spectrum (see [Methods](methods/index.md)).
- **Hann window.** We observed edge-related Fourier structure and added a Hann window to reduce
  boundary leakage. The measured comparison is on the Results page.
- **Wavelet transform.** The prototype's one-dimensional wavelet decomposition was replaced by a
  true two-dimensional one.
- **Richer fusion.** We added angular spectral descriptors, multiscale residual statistics,
  block-aware preprocessing, and OOF stacking. The new holdout controls the image sample within
  each comparison while keeping the reference set for direct historical comparison.

## Next steps

1. **Set aside a final test set.** We have looked at our current test images many times while
   making choices, so they are no longer truly unseen. We will keep a second, untouched set of
   10,000 test images from the same dataset for one final evaluation, and report every accuracy
   with a confidence range.
2. **Test compression and resizing.** We will re-save images with stronger JPEG compression and
   shrink them to 128x128 and 64x64, once with a low-pass (anti-aliasing) filter before
   shrinking and once without. This shows how robust the detector is, and tests our explanation
   that the dataset's own resizing removed most generator traces. It also applies the course's
   sampling and aliasing topic to real images.
3. **Test the noise features under compression.** The noise-residual study (done) showed that
   residual descriptors improve observed fusion performance. Their sensitivity to JPEG
   compression remains a hypothesis; report spectral and residual results separately.
4. **Explain the model.** Show which frequencies and residual statistics drive the OOF stack,
   next to where the two classes differ most.
5. **Final evaluation and report.** Fix the final features and classifiers, evaluate them once
   on the untouched test set, and summarize what simple frequency features can and cannot do.

## Limitations

- The face images were shrunk to 256x256 and saved as JPEG by the dataset authors, which may
  affect fine-detail statistics; their causal effect has not been established.
- All results come from one dataset and one generator (StyleGAN), so they do not show how well
  the method works on other generators.
- The improved fusion result is paired on identical reference and disjoint-holdout records, but
  the holdout still belongs to the same FFHQ/StyleGAN dataset; cross-generator evaluation remains
  necessary.
- CIFAKE and the face dataset differ in content, resolution, and generator, so they cannot be
  compared directly.

[Canonical results and limitations](results/index.md) · [Course deliverables](team.md#course-deliverables)
