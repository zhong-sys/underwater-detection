# CBAC GradScaler recovery diagnosis

- Actual optimizer update opportunities per group: `30`
- Maximum initial model-state absolute difference: `0.000e+00`
- Initial GradScaler scale: `65536`
- AMP: enabled through the actual trainer path; device: `cuda:1`

| Group | micro-batches | executed updates | skipped updates | detection loss finite | auxiliary loss finite | all pre-clip gradients finite | parameters finite |
|---|---:|---:|---:|---|---|---|---|
| A baseline single-view | 30 | 28 | 2 | True | True | False | True |
| B paired detection, CBAC lambda=0 | 30 | 28 | 2 | True | True | False | True |
| C paired detection, CBAC lambda=0.1 | 30 | 28 | 2 | True | True | False | True |

Per-update scale, unscale gradient state, `found_inf`, step/skip, and parameter finiteness are in [`summary.json`](summary.json).

This diagnostic did not modify formal training code, disable AMP, or start full training. C explicitly entered the effective lambda=0.1 branch during the diagnostic.
