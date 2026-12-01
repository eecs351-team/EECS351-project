# Regression fixture provenance

`contracts.json`, `numerical.npz`, and `predictions.npz` were captured from the
unmodified source at commit `37c0d02ab6c86ff50709ca88b750e135f4d3ed2c` before
moving any production code. They are small test fixtures, not published research
outputs. Do not regenerate them from the refactored implementation to make a
failing test pass.

- `numerical.npz`: a seed-351 32 x 32 image and its original FFT, DCT, DWT and
  band outputs; seed-352 256 x 256 feature vectors, their vertical-flip counterpart,
  and all twelve evaluation matrices. The larger image is reconstructed from the
  recorded seed in tests to avoid storing an unnecessary image array.
- `predictions.npz`: original combined-group LogisticRegressionCV predictions
  and FAKE probabilities on the deterministic synthetic parquet fixture used by
  `test_feature_comparison.py` (train 30/class seed 1, test 10/class seed 2).
- `contracts.json`: observed dependency versions, protected-evidence SHA-256
  checksums, CLI argument ASTs, feature/group/column order, estimator/grid/CV/PCA
  configurations, and original small-workflow metrics/metadata. Timing fields
  are recorded but excluded from behavioral equality comparisons.
- `legacy_{train,test}_features.npz`: first three and last three rows of the
  already-existing `outputs/run-20261120-173811/task2/features/` exports. Original
  keys, values, widths and dtypes are retained, with six rows per archive.
- `legacy_contract.json`: shapes/dtypes of those small archived extracts.

The capture environment is documented in [reproducibility](../../../docs/reproducibility.md).
Float64 numerical comparisons allow rtol=atol=1e-12 for library/platform roundoff;
discrete structure, ordering, predictions, and preserved evidence use exact checks.
The fitted synthetic model and full default-parameter snapshots are tied to the
captured dependency versions; review dependency changes separately from refactors.
