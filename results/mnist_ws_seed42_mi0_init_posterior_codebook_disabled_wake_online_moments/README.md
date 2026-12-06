@'
# MNIST: MI-Zero Wake-Sleep with Disabled Wake Estimator

## Experiment configuration

| Setting | Value |
|---|---:|
| Dataset | MNIST |
| Training / validation split | 48,000 / 12,000 |
| Random seed | 42 |
| Components M | 32 |
| Latent dimension d | 2 |
| Batch size | 128 |
| Learning rate | 1e-3 |
| Epochs | 10 |
| Categorical prior | Learned |
| Mutual-information weight beta | 0.0 |
| Initialization | Posterior-codebook |
| Warm-up checkpoint MI weight | 0.5 |
| Codebook shrinkage strength | 10 |
| Wake estimator | Disabled |
| Codebook update | Online moments |
| EMA decay | 0.99 |
| Minimum effective mass | 1.0 |
| Variance epsilon | 1e-4 |

## Selected results

| Metric | Result |
|---|---:|
| Best validation Wake epoch | 1 |
| Best validation Wake loss | 175.268777 |
| Final validation Wake loss | 180.978127 |
| Final reconstruction NLL | 179.690817 |
| Final aggregate posterior perplexity | 3.11 |
| Hard component utilization | 17 / 32 |
| Minimum codebook variance | 283.173981 |
| Mean codebook variance | 7837.537109 |
| Maximum codebook variance | 63890.882812 |
| Best validation MI epoch | 1 |
| Best validation MI | 1.848585 nats |

## Comparison with MI weight 0.5

Both experiments use the same recognition-only warm-up checkpoint
for posterior-codebook initialization. The training-stage MI weight
is the principal experimental difference.

Compared with the MI-0.5 run:

- Aggregate posterior perplexity decreases from 24.61 to 3.11.
- Hard component utilization decreases from 28 to 17 components.
- Mean codebook variance decreases from 26379.60 to 7837.54.
- Final validation Wake loss increases from 178.7842 to 180.9781.
- Final reconstruction NLL increases from 175.4172 to 179.6908.

## Interpretation

Removing the mutual-information contribution during Wake-Sleep
training substantially reduces categorical utilization and the
observed codebook variance expansion.

However, the codebook variance remains large. The experiment
therefore suggests that the training-stage MI objective contributes
to the observed behavior, but does not explain the entire
continuous latent-scale expansion.

These results describe a single-seed, 10-epoch experiment and
should not be interpreted as evidence of general superiority.

## Artifacts

- `history.json`: experiment configuration and epoch-wise metrics.
- `plots/`: training, validation, categorical, codebook and
  generation diagnostics.
- `diagnostics/`: component-to-digit association tables.

Model checkpoints are intentionally excluded from version control.
'@ | Set-Content -Path "$destination\README.md" -Encoding UTF8