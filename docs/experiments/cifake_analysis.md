---
title: CIFAKE DSP analysis workflow
---

<span id="cifake-dsp-analysis" class="legacy-anchor" aria-hidden="true"></span>

`src.experiments.cifake_analysis` validates local native 32 x 32 images, samples
balanced original train/test partitions, extracts eleven FFT/DCT/DWT features,
and writes training summaries, transform/distribution figures, and the synthetic
FIR/downsampling demonstration. This workflow does not train a classifier.

```bash
python -m src.experiments.cifake_analysis --data-dir datasets/CIFAKE --train-per-class 1000 --test-per-class 200 --seed 42 --output-dir outputs/cifake-new
python demo.py --output-dir outputs/cifake-demo-new
```

All prior arguments, including `--all`, remain available. Outputs are staged and
published only after both balanced splits and figures complete. Existing output
files may be replaced. Dataset paths cannot contain the output directory.

The [technical guide and original discussion](../task1.md) retain their published
URL. See [setup and validation](../reproducibility.md) and
[architecture](../architecture.md) for package locations and artifact contracts.
