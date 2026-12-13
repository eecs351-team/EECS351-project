---
title: Datasets
layout: research_page
nav_section: datasets
description: "Two image sources: a small-image method check and a native-resolution face study."
---
<span id="datasets" class="legacy-anchor" aria-hidden="true"></span>
<div class="dataset-panels">
  <section class="dataset-panel" id="140k-real-and-fake-faces-main-dataset"><h2>140k Real and Fake Faces</h2><dl><dt>Resolution</dt><dd>256 × 256, JPEG</dd><dt>REAL source</dt><dd>FFHQ photographs</dd><dt>FAKE source</dt><dd>StyleGAN</dd><dt>Source images</dt><dd>140,000, balanced classes</dd><dt>Project role</dt><dd>Main classification study and streaming exploration</dd></dl><a href="https://huggingface.co/datasets/RajuFace/140k-Real-and-Fake-Faces">Dataset and provenance</a></section>
  <section class="dataset-panel" id="cifake-method-check"><h2>CIFAKE</h2><dl><dt>Resolution</dt><dd>32 × 32</dd><dt>REAL source</dt><dd>CIFAR-10 photographs</dd><dt>FAKE source</dt><dd>Stable Diffusion 1.4</dd><dt>Source images</dt><dd>120,000, balanced classes</dd><dt>Project role</dt><dd>Exploratory DSP method check; no classifier trained</dd></dl><a href="https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images">Dataset and provenance</a></section>
</div>

## Face experiment splits

{% assign research = site.data.research %}{% assign counts = research.counts %}{% assign improvement = site.data.fusion_improvement %}{% assign holdout_per_class = improvement.counts.holdout | divided_by: 2 %}
<div class="split-bars"><section><h3>Training · {{ research.totals_display.train }}</h3><div class="balanced-bar"><span class="real">REAL {{ counts.train.REAL }}</span><span class="fake">FAKE {{ counts.train.FAKE }}</span></div><p class="small">validation-00000-of-00002.parquet</p></section><section><h3>Reference · {{ research.totals_display.test }}</h3><div class="balanced-bar"><span class="real">REAL {{ counts.test.REAL }}</span><span class="fake">FAKE {{ counts.test.FAKE }}</span></div><p class="small">Previously inspected test records</p></section><section><h3>Disjoint holdout · {{ improvement.counts_display.holdout }}</h3><div class="balanced-bar"><span class="real">REAL {{ holdout_per_class }}</span><span class="fake">FAKE {{ holdout_per_class }}</span></div><p class="small">Unused records from the same test shard</p></section></div>

The source **validation** shard supplies training data in this study; the test
shard is separate. Sampling uses seed {{ research.seed }}, with REAL = 0 and
FAKE = 1. Balanced classes give a 50% chance accuracy baseline.

The improved fusion experiment keeps this training set and the original 2,000
reference images, then adds a separate 2,000-image holdout from unused records in
the same test shard. The reference and holdout record sets are disjoint. All
improved-fusion choices use training CV only; the holdout is evaluated after
selection. This controls the image sample within each comparison without treating
the new holdout as a cross-generator test set.

## One face source, two access workflows

The code submission contains **only 10 demo JPEGs (5 REAL + 5 FAKE, about
295 KB)**, their original test-shard record IDs, and saved experimental evidence.
The full public datasets are omitted because of their size. Source URLs above
and the [pinned download instructions](../docs/reproducibility.md#dataset-preparation)
support full reproduction; the [small demo](reproducibility.md#quick-demo) runs
without those downloads.

**Local Parquet classification** supports spectral features, classifier
comparison, and noise-residual fusion. **RajuFace streaming** provides bounded,
balanced DSP exploration without training a classifier. These are workflows over
the same face dataset, rather than independent datasets.

<span id="grayscale-and-rgb-feature-records" class="legacy-anchor" aria-hidden="true"></span>
Spectral features use grayscale; color-dependent residual statistics also use
RGB. Fusion joins the same seeded images and ordered records.
[Preprocessing definitions](methods/index.md#preprocessing) and
[dataset preparation](../docs/reproducibility.md#dataset-preparation) provide the
exact conversion, pinned revision, shard paths, and sampling procedure.

## Selection rationale and limitations

- Aligned faces support comparisons of corresponding spatial regions.
- Native JPEG resolution and source processing may affect fine-detail statistics.
- The JPEG table control tests one compression cue; it does not establish general
  compression robustness.
- Streaming uses bounded prefix sampling, which is not globally uniform.
- CIFAKE differs in content, resolution, and generator. Its exploration does not
  establish cross-dataset detection performance.

<span id="why-not-genimage" class="legacy-anchor" aria-hidden="true"></span>
The [project history](progress.md#what-changed-from-the-proposal) records the move
from GenImage to CIFAKE and then the main face study.
[CIFAKE observations](results/cifake.md) · [Streaming technical record](../docs/rajuface.md)
