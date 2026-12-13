---
title: Overview
layout: research_home
nav_section: overview
description: "AI-generated image detection with interpretable DSP features, multiscale residual statistics, and a disjoint-holdout OOF RBF-SVM stack. University of Michigan EECS 351, Fall 2026."
permalink: /
---
<div id="ai-generated-image-detection-using-dsp-and-machine-learning" class="legacy-anchor" aria-hidden="true"></div>
<div id="on-this-site" class="legacy-anchor" aria-hidden="true"></div>
{% assign research = site.data.research %}
{% assign improvement = site.data.fusion_improvement %}
<section class="hero" id="project-overview">
  <div class="container hero-grid">
    <div>
      <p class="eyebrow">University of Michigan · EECS 351 · Fall 2026</p>
      <h1>Detecting AI-generated images through signal processing</h1>
      <p class="lede">Can interpretable spectral and residual statistics distinguish real photographs from generated images?</p>
      <p>Convincing generated faces are difficult to judge by eye. We study whether measurable patterns in image detail can help: frequency features describe texture, residual features describe fine variation, and classical machine learning combines those clues.</p>
      <div class="actions"><a class="button button-primary" href="{{ '/pages/results/index.html#improved-fusion' | relative_url }}">Explore improved results</a><a class="button button-secondary" href="{{ '/pages/methods/index.html' | relative_url }}">View methods</a></div>
    </div>
    <figure class="hero-figure">
      <a href="{{ '/docs/figures/faces/real_vs_fake.png' | relative_url }}" aria-label="View the original real and generated face examples"><img src="{{ '/docs/figures/faces/real_vs_fake.png' | relative_url }}" width="1440" height="780" alt="Four FFHQ photographs above four StyleGAN-generated faces, sampled from the training shard" fetchpriority="high"></a>
      <figcaption>REAL photographs above; generated faces below. <a href="{{ '/pages/datasets.html' | relative_url }}">Dataset and experimental split</a>.</figcaption>
    </figure>
  </div>
</section>
<section class="metric-strip" aria-label="Best disjoint-holdout result and experimental scope"><div class="container">
  <dl class="metrics"><div><dt>Best disjoint-holdout accuracy</dt><dd>{{ improvement.best.accuracy_display }}</dd></div><div><dt>ROC AUC · same configuration</dt><dd>{{ improvement.best.auc_display }}</dd></div><div><dt>Training / holdout images</dt><dd>{{ improvement.counts_display.train }} / {{ improvement.counts_display.holdout }}</dd></div></dl>
  <p class="small metric-note">{{ improvement.best.model_label }} · 1,257 spectral + 109 residual features. On the held-out records, accuracy rises from {{ improvement.baseline_holdout.accuracy_display }} to {{ improvement.best.accuracy_display }}; on the previously inspected reference set it rises from {{ improvement.baseline_reference.accuracy_display }} to {{ improvement.best_reference.accuracy_display }}. This is strong same-dataset evidence, not proof of cross-generator generalization.</p>
</div></section>
<section class="section" id="research-pipeline"><div class="container">
  <div class="section-intro"><h2>From image statistics to a prediction</h2><p>Complementary spectral and residual branches feed an out-of-fold RBF-SVM stack.</p></div>
  {% include research_pipeline.html %}
</div></section>
<section class="section section-tint"><div class="container">
  <h2>What the experiments show</h2>
  <div class="findings">
    <article class="finding"><h3><a href="{{ '/pages/results/index.html#dsp-feature-comparison' | relative_url }}">Retain spectral detail</a></h3><p>Finer frequency representations outperform coarse band ratios in the face feature study.</p></article>
    <article class="finding"><h3><a href="{{ '/pages/results/index.html#hann-window-comparison' | relative_url }}">Account for image boundaries</a></h3><p>Hann tapering reduces edge-related Fourier leakage. Windowed features are evaluated separately.</p></article>
    <article class="finding"><h3><a href="{{ '/pages/results/index.html#noise-residual-features' | relative_url }}">Measure residual variation</a></h3><p>Fine texture, edges, noise, and processing artifacts supply additional statistical cues.</p></article>
    <article class="finding"><h3><a href="{{ '/pages/results/index.html#improved-fusion' | relative_url }}">Combine and stack</a></h3><p>The OOF stack reaches {{ improvement.best.accuracy_display }} on the disjoint holdout, up from {{ improvement.baseline_holdout.accuracy_display }} for the published-style baseline.</p></article>
  </div>
</div></section>
<section class="section" id="grader-cheat-sheet"><div class="container">
  <h2>Connection to EECS 351</h2>
  <p>We apply <strong>change of basis (FFT/DCT/DWT)</strong>, <strong>frequency-domain analysis</strong>, and <strong>linear filtering and convolution</strong> in the detector, plus a separate <strong>sampling and aliasing</strong> demonstration. Beyond the course, we use <strong>RBF SVMs, PCA, and out-of-fold stacking</strong>.</p>
  <ul class="link-list"><li><a href="{{ '/pages/methods/index.html' | relative_url }}">FFT, DCT &amp; DWT</a></li><li><a href="{{ '/pages/methods/filtering-sampling.html' | relative_url }}">Filtering &amp; aliasing demonstration</a></li><li><a href="{{ '/pages/classification.html' | relative_url }}">Classifier definitions</a></li><li><a href="{{ '/pages/background.html' | relative_url }}">Research background</a></li></ul>
  <p><a href="{{ '/pages/methods/index.html#course-tools' | relative_url }}">See how each tool is used and where its output appears</a>. Sampling is demonstrated separately on a synthetic signal; robustness to resizing real faces has not been established.</p>
  <p><a href="{{ '/pages/results/index.html#what-we-learned' | relative_url }}">What we learned</a> · <a href="{{ '/pages/reproducibility.html#quick-demo' | relative_url }}">Run the small offline demo</a> · <a href="{{ '/pages/team.html' | relative_url }}">Who did what</a></p>
</div></section>
