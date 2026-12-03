---
title: RajuFace DSP analysis workflow
---

<span id="rajuface-dsp-analysis" class="legacy-anchor" aria-hidden="true"></span>

`src.experiments.rajuface_analysis` inspects Hugging Face schema and revision,
samples balanced encoded rows with a bounded buffer, retains native 256 x 256
images, and exports shared eleven-feature analysis. It is exploratory and does
not train or apply a CIFAKE classifier.

```bash
python -m src.experiments.rajuface_analysis --per-class 10 --seed 42 --revision 1f99c8e831601e3a300dd3de670df23384a9be6c --output-dir outputs/rajuface/demo-new
```

Existing `--dataset-id`, `--split`, `--revision`, `--buffer-size`, `--max-scan`,
`--cache-dir`, and output arguments remain available. A run records skipped
images, source indices, generator names, class counts, and the resolved commit.
It refuses any existing output directory and publishes by renaming a complete
stage. Sampling has prefix/order bias; stream failures do not silently restart.

The [technical guide and original discussion](../rajuface.md) retain their URL.
See [reproducibility](../reproducibility.md) for environment and dataset setup.
