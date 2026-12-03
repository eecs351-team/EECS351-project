---
title: "Noise-residual features"
---

<a id="task-4-noise-residual-features"></a>

<span id="noise-residual-features" class="legacy-anchor" aria-hidden="true"></span>

Ethan Kocheril, Jiayuan Zhu, Zhirui Wang, Ziyi Xie

A camera photograph contains sensor noise: photon shot noise, whose variance
grows with brightness, on top of a read-noise floor. Demosaicing, in-camera
processing, resizing, and JPEG then shape that noise. A generator has no sensor;
it synthesizes fine texture instead. This experiment asks whether simple,
classical descriptions of an image's **noise residual** separate real FFHQ faces
from StyleGAN faces, and whether they add information to the spectral features.

Abbreviations: DWT = Discrete Wavelet Transform, MAD = median absolute deviation,
ACF = autocorrelation function, LR = Logistic Regression, SVM = Support Vector
Machine, RBF = radial basis function, PCA = principal component analysis,
CI = confidence interval, AUC = area under the ROC curve (0.5 = chance).

## Residuals

Each image $$I$$ (grayscale in [0, 1], native 256x256) is split into a smooth part
and a residual:

$$
r = I - (g_\sigma * I), \qquad \sigma = 1 \text{ pixel},
$$

where $$g_\sigma$$ is a Gaussian low-pass filter with reflect boundaries. The residual is the high-pass
part of the image: fine noise plus the sharpest edges and texture. Two other
classical residuals are used alongside it:

- **Median residual** $$I - \mathrm{median}_{3\times3}(I)$$. The median filter is
  edge-preserving and uses reflect boundaries; texture and edge variation can
  still remain in its residual.
- **Finest wavelet band.** The level-1 diagonal (HH) band of an orthonormal db4
  DWT with periodization. The robust MAD-based estimate
  $$\hat\sigma = \mathrm{median}(|HH_1|) / 0.6745$$ estimates the standard
  deviation under an additive Gaussian-noise model. Natural image texture,
  edges, and processing artifacts may also contribute to these coefficients.

## Features

| Group | Size | Definition |
| --- | ---: | --- |
| Noise level | 6 | log10 of: wavelet MAD $$\hat\sigma$$; standard deviation of the Gaussian and median residuals; 10th, 25th and 50th percentiles of the residual standard deviation over 8x8 blocks (low percentiles = flattest regions) |
| Noise vs. brightness | 8 | Noise level function: in the flatter half of 8x8 blocks, the mean residual variance for each of 8 brightness bins (log10) |
| Residual statistics | 6 | Skewness, log kurtosis, and near-zero fraction of each residual (Gaussian noise has kurtosis 3) |
| Residual autocorrelation | 12 | Normalized ACF of the Gaussian residual at the 12 distinct lags within +/-2 pixels; by the Wiener-Khinchin theorem this is the inverse FFT of the residual's power spectrum |
| Noise level per region | 16 | Wavelet MAD $$\hat\sigma$$ (log10) on each tile of a 4x4 grid of the aligned face |
| Color noise | 5 | Correlation of the R, G and B residuals (3 pairs); chroma-to-luma residual ratios $$\mathrm{std}(r_R - r_G)/\mathrm{std}(r_Y)$$ and $$\mathrm{std}(r_B - (r_R + r_G)/2)/\mathrm{std}(r_Y)$$ (log10) |
| All noise features | 53 | All six groups |

Grayscale uses Pillow's exact 8-bit ITU-R 601 conversion, so it is identical to
the spectral experiments. The features were checked on synthetic signals: the
wavelet MAD estimate recovers the standard deviation of added white noise within
5%, the ACF of white noise is near zero beyond lag 1, horizontally smoothed noise
produces horizontal correlation, and the noise level function rises for
brightness-dependent noise and stays flat for constant noise.

## Setup

- **Data.** The same images as the spectral experiments: 5,000 REAL + 5,000 FAKE
  training images from the validation shard, 1,000 + 1,000 test images from the
  test shard, seed 42. Rows are joined to the spectral features by record ID.
- **Models.** LR on every group; LR and RBF SVM on all noise features, on the
  combined spectral features (1,194), and on spectral + noise (1,247).
- **Preprocessing.** StandardScaler fitted inside each training fold. The 1,194
  spectral columns are reduced to 100 PCA components, exactly as in the
  [classifier comparison](task3.md). For spectral + noise, PCA is applied **only
  to the spectral columns**; the 53 noise columns are standardized and passed
  through, so they are not drowned out by the much wider spectral block.
- **Model selection.** Same grids and stratified 5-fold CV as the classifier
  comparison, on training images only. The test shard is used once per model.
- **Uncertainty.** 95% Wilson intervals for each accuracy, and exact McNemar
  tests for paired comparisons on the same 2,000 test images.

## Run

```bash
python -m src.experiments.noise_residual --spectral-dir outputs/faces-new/features --output-dir outputs/noise-new
```

See the [workflow page](experiments/noise_residual.md) for inputs and outputs.

## Results

The following metrics and paired outcomes are rendered from the published CSV
records through the shared website data layer. The spectral rows reproduce the
classifier comparison's combined-feature rows: same images, pipeline, grid, and
folds. This is the current research test set, which has informed repeated
research decisions.

{% include research_noise_table.html %}

{% include research_paired_tests.html %}

![Test accuracy for every noise feature set and classifier, and the confusion matrix of the best model](figures/noise/noise_classification.png)

### What differs between the classes

![Grayscale faces, their Gaussian residuals, and a zoomed residual crop](figures/noise/noise_examples.png)

![Per-feature Cohen's d of the noise features and per-region noise level effects](figures/noise/noise_effects.png)

- **Generated faces are slightly cleaner.** The residual standard deviation is
  lower for FAKE faces (Cohen's d about -0.3 for both the Gaussian and the median
  residual), the strongest single noise feature.
- **Color.** FAKE residuals in the R and B channels are more correlated
  (d = +0.15), and FAKE faces have less independent blue-channel noise
  (d = -0.11), an observed channel relationship. A sensor/demosaicing explanation remains
  a hypothesis, not an isolated causal result.
- **Region.** FAKE faces have more fine-scale noise at the top center (hair and
  forehead, d = +0.17) and less in the lower face (d down to -0.08).

![Noise level function by class and the distribution of the global wavelet noise estimate](figures/noise/noise_level.png)

- **Noise vs. brightness.** Between brightness 0.3 and 0.7, mostly skin, REAL
  faces have more residual variance than FAKE faces. Both curves fall with
  brightness, which is the **opposite** of raw sensor shot noise. After the
  dataset's 4x downsampling and JPEG compression, the residual is dominated by
  fine texture and processing rather than by raw sensor noise, so these features
  should be described as noise-residual statistics, not as a sensor-noise
  detector.

![Class-average 5x5 residual autocorrelation and its difference](figures/noise/noise_acf.png)

- **Autocorrelation.** FAKE residuals are slightly more correlated vertically
  (lags (+/-1, 0) and (+/-2, 0), about +0.012): their fine noise is a little
  less white.

## Discussion

- **Fusion improves both evaluated classifiers on these test images.** The
  paired table reports each gain and exact p-value. This is consistent with
  complementary predictive information, while repeated use of this test set
  limits confirmation.
- **Noise-only is competitive with spectral-only.** A non-significant difference
  for Logistic Regression does not establish equivalence. The RBF SVM comparison
  is significant at an unadjusted 0.05 threshold; the full paired evidence is
  reported above without implying broad generalization.
- **Individual groups are weak, while their combination is useful here.** The
  plotted training effects are small (|d| ≤ 0.32). Predictive interactions and
  correlated cues are possible explanations; their independence was not proved.
- **Feature representation and classifier choice both matter.** These experiments
  do not establish a universal ranking of their importance. Fold-fitted fusion
  and the earlier LogisticRegressionCV representation study use different
  training procedures and should not be treated as one controlled ablation.

## Limitations

- **The test set has been used many times.** p-values are computed on a test
  set that has informed earlier choices, and several comparisons were made. They
  are strong evidence, not a final result; the untouched holdout remains planned.
- **One RBF SVM choice is at the edge of its grid:** C = 100 for spectral +
  noise. A wider C range could change that row slightly.
- **Not raw sensor noise.** The dataset authors downsampled the images 4x and
  saved them as JPEG, which averages out and quantizes sensor noise. The features
  may partly reflect content, sharpness, or processing differences between the
  FFHQ and StyleGAN pipelines rather than the presence of a sensor.
- **One dataset and one generator.** Robustness to recompression and resizing,
  and generalization to other generators, are not tested.
