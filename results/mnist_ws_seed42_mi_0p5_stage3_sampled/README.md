# Stage 3 — Sampled Wake Codebook Estimator

## Configuration

- Dataset: MNIST (48,000 training / 12,000 validation)
- Random seed: 42
- Components: 32
- Latent dimension: 2
- Batch size: 128
- Learning rate: 1e-3
- Training epochs: 20
- Categorical prior: learned
- Mutual-information weight: 0.5
- Wake codebook estimator: sampled

## Initialization

Initialized from the Stage 2 best-validation-MI checkpoint
(epoch 19). Model parameters were restored; fresh optimizers
were constructed for Stage 3.

## Results

| Metric | Value |
|---|---:|
| Best validation Wake epoch | 6 |
| Best validation Wake loss | 179.512495 |
| Final validation Wake loss | 190.419119 |
| Final reconstruction NLL | 167.580590 |
| Best validation MI epoch | 20 |
| Best validation MI | 3.416414 nats |
| Final aggregate posterior perplexity | 31.74 |
| Final hard component utilization | 32/32 |
| Codebook variance min / mean / max | 14.6221 / 24.7206 / 41.7003 |

## Method

The categorical-prior, decoder, and statistical-codebook
contributions to the Wake objective are estimated using
posterior samples. The Sleep objective and mutual-information
regularization remain unchanged.

## Archived artifacts

- `history.json`: experiment configuration and epoch history
- `diagnostics/`: validation component-digit contingency tables
- `plots/`: training, validation, codebook, reconstruction,
  and generation diagnostics

Model checkpoints remain in the local Git-ignored `checkpoints/`
directory.
