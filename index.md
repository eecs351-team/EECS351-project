---
title: Overview
layout: research_home
nav_section: overview
description: "AI-Generated Image Detection Using DSP and Machine Learning. A University of Michigan EECS 351 student research project."
permalink: /
---
<div id="ai-generated-image-detection-using-dsp-and-machine-learning" class="legacy-anchor" aria-hidden="true"></div>
<div id="on-this-site" class="legacy-anchor" aria-hidden="true"></div>
{% assign research = site.data.research %}
<section class="hero">
  <div class="container hero-grid">
    <div>
      <p class="eyebrow">University of Michigan · EECS 351 · Fall 2026</p>
      <h1>Detecting AI-generated images through signal processing</h1>
      <p class="lede">Can interpretable spectral and residual statistics distinguish real photographs from AI-generated images?</p>
      <p>We investigate Fourier, cosine, wavelet, and fine-residual representations, then evaluate their complementary information with conventional machine learning.</p>
      <div class="actions"><a class="button button-primary" href="{{ '/pages/results/index.html' | relative_url }}">Explore results</a><a class="button button-secondary" href="{{ '/pages/methods/index.html' | relative_url }}">View methodology</a></div>
    </div>
    <figure class="hero-figure">
      <a href="{{ '/docs/figures/faces/real_vs_fake.png' | relative_url }}" aria-label="View original real and generated face examples"><img src="{{ '/docs/figures/faces/real_vs_fake.png' | relative_url }}" width="1440" height="780" alt="Four FFHQ photographs in the top row and four StyleGAN-generated faces in the bottom row" fetchpriority="high"></a>
      <figcaption><strong>Similar appearance. Different statistical signatures?</strong> REAL photographs above; StyleGAN faces below. Seeded examples from the training shard.</figcaption>
    </figure>
  </div>
</section>
{% if research %}
<section class="metric-strip" aria-label="Current experimental scope and headline results"><div class="container">
  <dl class="metrics"><div><dt>Best observed test accuracy</dt><dd>{{ research.best.accuracy_display }}</dd></div><div><dt>ROC AUC · same configuration</dt><dd>{{ research.best.auc_display }}</dd></div><div><dt>Training / test images</dt><dd>{{ research.totals_display.train }} / {{ research.totals_display.test }}</dd></div><div><dt>Balanced chance baseline</dt><dd>50%</dd></div></dl>
  <p class="small metric-note">{{ research.best.classifier }} · {{ research.best.description }}. Current face test set; generalization to other generators is unestablished.</p>
</div></section>
{% endif %}
<section class="section" id="project-overview"><div class="container split-layout">
  <div><p class="eyebrow">Research question</p><h2>Measure the image beyond its appearance.</h2><p>A generated face may look convincing while differing from a photograph in the distribution of energy across frequencies, scales, and directions.</p><p>Our contribution is a reproducible comparison of interpretable DSP representations and six conventional classifiers. We investigate the evidence in a defined face dataset, rather than assume a universal generator fingerprint.</p><a href="{{ '/pages/background.html' | relative_url }}">Read the research background</a></div>
  <div><h3>From coarse bands to richer representations</h3>{% include research_progression.html %}<p class="small">Selected historical test results. The LogisticRegressionCV feature experiment and the PCA/classifier comparison use different training procedures; this is a research progression, not a controlled one-variable ablation. <a href="{{ '/pages/results/index.html#dsp-feature-comparison' | relative_url }}">Read the comparison context.</a></p></div>
</div></section>
<section class="section section-tint"><div class="container"><div class="section-intro"><p class="eyebrow">From pixels to evidence</p><h2>An interpretable research pipeline.</h2><p>All image transformations preserve the native input resolution. Feature definitions and model selection are explicit and reproducible.</p></div>{% include research_pipeline.html %}</div></section>
<section class="section"><div class="container"><p class="eyebrow">What the experiments show</p><h2>Structure matters more than a single frequency band.</h2><div class="findings">
  <article class="finding"><h3>Wide bands lose useful detail</h3><p>Basic energy ratios provide limited class separation. Keeping finer spectral structure improves Logistic Regression on the current face test set.</p><a href="{{ '/pages/results/index.html#dsp-feature-comparison' | relative_url }}">Compare all feature groups</a></article>
  <article class="finding"><h3>Boundary handling matters</h3><p>Hann tapering reduces edge-related frequency-axis artifacts. Windowed radial features are evaluated separately from the combined representation.</p><a href="{{ '/pages/results/index.html#hann-window-comparison' | relative_url }}">Inspect the window comparison</a></article>
  <article class="finding"><h3>Residual statistics complement spectra</h3><p>Residuals summarize fine texture, edges, noise, and processing artifacts. Combining 53 residual descriptors with spectral features improves observed accuracy on the same face test images.</p><a href="{{ '/pages/results/index.html#noise-residual-features' | relative_url }}">See the noise-residual results</a></article>
  <article class="finding"><h3>A nonlinear boundary performs best</h3><p>RBF SVM has the highest observed test accuracy among the evaluated configurations. The current test set has informed research decisions.</p><a href="{{ '/pages/results/index.html#classifier-comparison' | relative_url }}">Explore classifiers and limitations</a></article>
</div></div></section>
<section class="section section-tint"><div class="container"><p class="eyebrow">Experimental scope</p><h2>Two datasets, distinct roles.</h2><div class="dataset-panels"><article class="dataset-panel"><h3>140k Real and Fake Faces</h3><p><strong>256 × 256 · FFHQ / StyleGAN</strong></p><p>Main classification study: balanced training and testing from separate files. The source contains 140,000 images; the reported classification run uses 12,000.</p><a href="{{ '/pages/datasets.html#140k-real-and-fake-faces-main-dataset' | relative_url }}">View face dataset and split</a></article><article class="dataset-panel"><h3>CIFAKE</h3><p><strong>32 × 32 · CIFAR-10 / Stable Diffusion 1.4</strong></p><p>Initial validation of shared DSP extraction. Its image content, resolution, and generator differ from the face experiment.</p><a href="{{ '/pages/datasets.html#cifake-method-check' | relative_url }}">View the method-check dataset</a></article></div></div></section>
<section class="section"><div class="container split-layout"><div><p class="eyebrow">Selected scientific view</p><h2>The spectrum is a measurement, not a verdict.</h2><p>Real and generated faces have broadly similar Fourier spectra. Class-level summaries and held-out classification quantify differences that are difficult to establish from a single image.</p><a href="{{ '/pages/results/index.html#frequency-domain-observations' | relative_url }}">Read frequency-domain observations</a></div><div>{% include figure.html src="/docs/figures/faces/face_examples.png" width="1500" height="1400" alt="A real and generated face, each with grayscale, Fourier power, and cosine coefficient representations" caption="Training examples from the main face experiment. Similar spectra motivate numerical features rather than visual authenticity judgments." %}</div></div></section>
<section class="section section-tint" id="grader-cheat-sheet"><div class="container"><p class="eyebrow">Connection to EECS 351</p><h2>Course concepts in the implementation.</h2><div class="resource-grid"><article class="resource"><h3>Representations &amp; frequency</h3><p>FFT, DCT, DWT, and a Hann window connect image statistics to basis representations.</p><a href="{{ '/pages/methods/index.html' | relative_url }}">Transform methods</a></article><article class="resource"><h3>Filtering, sampling &amp; aliasing</h3><p>A synthetic FIR and decimation demonstration, and Gaussian low-pass noise residuals on the face images. A face resizing study remains planned.</p><a href="{{ '/pages/methods/filtering-sampling.html' | relative_url }}">Filtering and sampling demonstration</a></article><article class="resource"><h3>Machine learning beyond class</h3><p>Logistic Regression and five additional classifiers evaluate the extracted representations.</p><a href="{{ '/pages/classification.html' | relative_url }}">Model and evaluation details</a></article></div><p class="small">This mapping documents implementation; formal course-requirement coverage remains subject to instructor confirmation.</p></div></section>
