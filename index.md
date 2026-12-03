---
title: Overview
layout: research_home
nav_section: overview
description: "AI-Generated Image Detection Using DSP and Machine Learning. University of Michigan EECS 351, Fall 2026."
permalink: /
---
<div id="ai-generated-image-detection-using-dsp-and-machine-learning" class="legacy-anchor" aria-hidden="true"></div>
<div id="on-this-site" class="legacy-anchor" aria-hidden="true"></div>
{% assign research = site.data.research %}
<section class="hero" id="project-overview">
  <div class="container hero-grid">
    <div>
      <p class="eyebrow">University of Michigan · EECS 351 · Fall 2026</p>
      <h1>Detecting AI-generated images through signal processing</h1>
      <p class="lede">Can interpretable spectral and residual statistics distinguish real photographs from generated images?</p>
      <div class="actions"><a class="button button-primary" href="{{ '/pages/results/index.html' | relative_url }}">Explore results</a><a class="button button-secondary" href="{{ '/pages/methods/index.html' | relative_url }}">View methods</a></div>
    </div>
    <figure class="hero-figure">
      <a href="{{ '/docs/figures/faces/real_vs_fake.png' | relative_url }}" aria-label="View the original real and generated face examples"><img src="{{ '/docs/figures/faces/real_vs_fake.png' | relative_url }}" width="1440" height="780" alt="Four FFHQ photographs above four StyleGAN-generated faces, sampled from the training shard" fetchpriority="high"></a>
      <figcaption>REAL photographs above; generated faces below. <a href="{{ '/pages/datasets.html' | relative_url }}">Dataset and experimental split</a>.</figcaption>
    </figure>
  </div>
</section>
<section class="metric-strip" aria-label="Best observed result and experimental scope"><div class="container">
  <dl class="metrics"><div><dt>Best observed test accuracy</dt><dd>{{ research.best.accuracy_display }}</dd></div><div><dt>ROC AUC · same configuration</dt><dd>{{ research.best.auc_display }}</dd></div><div><dt>Training / test images</dt><dd>{{ research.totals_display.train }} / {{ research.totals_display.test }}</dd></div></dl>
  <p class="small metric-note">{{ research.best.classifier }} · spectral + noise features · balanced FFHQ / StyleGAN samples. This test set has informed research decisions; unseen-generator performance remains unestablished.</p>
</div></section>
<section class="section" id="research-pipeline"><div class="container">
  <div class="section-intro"><h2>From image statistics to a prediction</h2><p>Two complementary views of each image feed a conventional classifier.</p></div>
  {% include research_pipeline.html %}
</div></section>
<section class="section section-tint"><div class="container">
  <h2>What the experiments show</h2>
  <div class="findings">
    <article class="finding"><h3><a href="{{ '/pages/results/index.html#dsp-feature-comparison' | relative_url }}">Retain spectral detail</a></h3><p>Finer frequency representations outperform coarse band ratios in the face feature study.</p></article>
    <article class="finding"><h3><a href="{{ '/pages/results/index.html#hann-window-comparison' | relative_url }}">Account for image boundaries</a></h3><p>Hann tapering reduces edge-related Fourier leakage. Windowed features are evaluated separately.</p></article>
    <article class="finding"><h3><a href="{{ '/pages/results/index.html#noise-residual-features' | relative_url }}">Measure residual variation</a></h3><p>Fine texture, edges, noise, and processing artifacts supply additional statistical cues.</p></article>
    <article class="finding"><h3><a href="{{ '/pages/results/index.html#spectralnoise-fusion' | relative_url }}">Combine both views</a></h3><p>Spectral–noise fusion with RBF SVM gives the best observed result on these test images.</p></article>
  </div>
</div></section>
<section class="section" id="grader-cheat-sheet"><div class="container">
  <h2>Connection to EECS 351</h2>
  <p>Basis representations, frequency analysis, filtering, and sampling underpin the research. Conventional machine learning evaluates the extracted features.</p>
  <ul class="link-list"><li><a href="{{ '/pages/methods/index.html' | relative_url }}">FFT, DCT &amp; DWT</a></li><li><a href="{{ '/pages/methods/filtering-sampling.html' | relative_url }}">Filtering &amp; aliasing demonstration</a></li><li><a href="{{ '/pages/classification.html' | relative_url }}">Classifier definitions</a></li><li><a href="{{ '/pages/background.html' | relative_url }}">Research background</a></li></ul>
  <p class="small">Formal course-requirement coverage remains subject to instructor confirmation.</p>
</div></section>
