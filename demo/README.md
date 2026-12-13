# Quick Demo

A small run that shows what our code does, with no dataset download.
It uses 10 sample faces (5 REAL, 5 FAKE) that are already in this folder.

## Run

From the repository root:

```bash
python -m pip install -r requirements.txt
python demo/run_demo.py
```

Use Python 3.10+. Dependency installation requires internet; the demo then runs
offline, usually in a few seconds after startup. No model checkpoint is needed.

## What it does

`run_demo.py` uses the same feature code as our full experiments (`src/`):

1. Loads each face with the same preprocessing as the experiments (JPEG -> RGB / grayscale in [0, 1]).
2. Computes the **spectral features**: 11 FFT/DCT/DWT band ratios and the radial FFT spectrum
   (`src/features/band_features.py`, `src/features/spectral.py`).
3. Computes the **noise-residual features**: 53 values describing `I - blur(I)`
   (`src/features/noise.py`).
4. Prints a few of these features for each image and saves a figure to
   `demo/output/demo_output.png`.
5. Prints the test accuracy from our full runs (2,000 test images), read from
   `docs/results/`. Ten images are not enough to train a classifier, so the demo
   does not train one or make per-image REAL/FAKE predictions. These saved
   accuracies are not recomputed by the demo.

## Expected output

```text
file        label    FFT high    DWT L1  noise sigma  ACF(0,1)
real_1.jpg  REAL      0.01189    0.4095        0.920     0.333
...
fake_1.jpg  FAKE      0.00438    0.4098        0.691    -0.047
...

Full-run test accuracy (chance = 50%):
  Task 2  11 band ratios, LR                    55.5%
  Task 2  combined spectral (1194), LR          68.2%
  Task 3  combined spectral, RBF SVM            74.2%
  Task 4  noise features only (53), RBF SVM     76.7%
  Task 4  spectral + noise, RBF SVM             78.3%
  Final   OOF stack, disjoint holdout           83.6%
```

![Demo output](example_output.png)

- **Left:** one REAL and one FAKE face.
- **Second column:** their log FFT spectra.
- **Third column:** noise residuals (center crop).
- **Top right:** radial spectrum of all 10 images. FAKE faces (StyleGAN) tend to have
  less high-frequency power.
- **Bottom right:** wavelet noise estimate for each image.

## Full experiments

The full pipeline needs the 140k Real and Fake Faces parquet shards (see the
[full reproduction guide](../docs/reproducibility.md#dataset-preparation)).

## Sample images

The 10 images come from the test shard of
[140k Real and Fake Faces](https://huggingface.co/datasets/RajuFace/140k-Real-and-Fake-Faces):
REAL = FFHQ (NVIDIA, CC BY-NC-SA 4.0), FAKE = StyleGAN. Original record IDs are in
`sample_faces/sources.csv`. The JPEG bytes were copied without re-encoding.
