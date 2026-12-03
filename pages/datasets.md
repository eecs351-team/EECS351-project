---
title: Datasets
layout: research_page
nav_section: datasets
description: "Two image sources, different experimental roles. Native resolution and data provenance remain explicit."
---
<span id="datasets" class="legacy-anchor" aria-hidden="true"></span>
<div class="dataset-panels">
  <section class="dataset-panel" id="140k-real-and-fake-faces-main-dataset"><p class="eyebrow">Main classification study</p><h2>140k Real and Fake Faces</h2><dl><dt>Resolution</dt><dd>256 × 256, JPEG</dd><dt>REAL</dt><dd>FFHQ face photographs</dd><dt>FAKE</dt><dd>StyleGAN-generated faces</dd><dt>Source size</dt><dd>140,000 images, balanced classes</dd><dt>Source splits</dt><dd>100,000 train / 20,000 validation / 20,000 test</dd></dl><a href="https://huggingface.co/datasets/RajuFace/140k-Real-and-Fake-Faces">Dataset and provenance on Hugging Face</a></section>
  <section class="dataset-panel" id="cifake-method-check"><p class="eyebrow">Initial method check</p><h2>CIFAKE</h2><dl><dt>Resolution</dt><dd>32 × 32</dd><dt>REAL</dt><dd>CIFAR-10 object photographs</dd><dt>FAKE</dt><dd>Stable Diffusion 1.4 images</dd><dt>Source size</dt><dd>120,000 images, balanced classes</dd><dt>Reported analysis</dt><dd>2,000 training / 400 test images; no classifier trained</dd></dl><a href="https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images">CIFAKE dataset on Kaggle</a></section>
</div>

## Historical face experiment split

{% assign counts = site.data.research.counts %}
<div class="split-bars"><section><h3>Training · {{ site.data.research.totals.train }} images</h3><div class="balanced-bar"><span class="real">REAL {{ counts.train.REAL }}</span><span class="fake">FAKE {{ counts.train.FAKE }}</span></div><p class="small">Source: validation-00000-of-00002.parquet</p></section><section><h3>Testing · {{ site.data.research.totals.test }} images</h3><div class="balanced-bar"><span class="real">REAL {{ counts.test.REAL }}</span><span class="fake">FAKE {{ counts.test.FAKE }}</span></div><p class="small">Source: test-00000-of-00002.parquet</p></section></div>

The training shard contributes all 5,000 images of each class; the separate test
shard contributes 1,000 per class selected with seed 42. These are experiment
roles: the dataset's **validation** file is the training source in this study.
REAL = 0 and FAKE = 1. Equal class counts give a 50% accuracy chance baseline.

{% include figure.html src="/docs/figures/transforms.png" width="2600" height="1200" alt="CIFAKE real and generated object examples and their Fourier, cosine, and wavelet transforms" caption="The initial CIFAKE analysis checks shared feature extraction at native 32 × 32 resolution. It is not a controlled counterpart to the higher-resolution face classification study." %}

## Grayscale and RGB feature records

The spectral experiments use Pillow L grayscale; residual extraction also loads
RGB for channel-dependent statistics. Both retain native 256 × 256 resolution.
Noise-residual fusion uses the same seeded samples and ordered spectral NPZ
records, rejecting mismatched record IDs or labels.

## One face source, two access workflows

**Local Parquet classification** extracts features from the two downloaded shards
and trains models. **Streaming RajuFace exploration** reads a bounded, balanced
subset from Hugging Face and exports DSP statistics without training a classifier.
These are two workflows over the same underlying face dataset.

The pinned revision is
`1f99c8e831601e3a300dd3de670df23384a9be6c`. Streaming records the resolved revision,
source-row IDs, generator metadata, skipped images, and class quotas. Its prefix
buffer sampling is not a globally uniform sample.

## Selection rationale and limitations

- Aligned faces permit comparisons of approximately corresponding spatial regions.
- Native 256 × 256 JPEG images retain less fine detail than their upstream sources;
  the effect on detection requires a controlled robustness experiment.
- Matching JPEG table statistics and a table-only control provide a limited check
  for a compression shortcut; they do not establish general compression robustness.
- CIFAKE differs in resolution, content, and generator. Cross-dataset performance
  has not been demonstrated by comparing these exploratory analyses.

## Why not GenImage?

The proposal initially considered GenImage [\[1\]](references.md). The team could
not reassemble its split ZIP archive into a usable file, so it moved to CIFAKE
and then selected the face dataset for the main study.

[Prepare the data](reproducibility.md) · [Read project history](progress.md) ·
[CIFAKE analysis record](results/cifake.md) · [Streaming analysis record](../docs/rajuface.md)
