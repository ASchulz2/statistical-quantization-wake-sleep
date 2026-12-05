# MNIST: Online Moments with Pre-Wake Codebook Updates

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
| Mutual-information weight beta | 0 |
| Initialization | Random |
| Wake estimator | Analytic |
| Codebook update | Online moments |
| EMA decay | 0.99 |
| Minimum effective mass | 1.0 |
| Variance epsilon | 1e-4 |

## Learning architecture

The experiment uses the revised learning sequence:

1. Recognition: estimate q_phi(k,z|x).
2. Statistical codebook update: update p_eta(z|k) from
   responsibility-weighted posterior sufficient statistics.
3. Wake: update the decoder and categorical prior.
4. Sleep: update the recognition model using generated observations.

The recognition posterior parameters are computed once before Wake
and reused for both the statistical codebook update and Wake objective.

## Selected results

| Metric | Result |
|---|---:|
| Best validation Wake epoch | 10 |
| Best validation Wake loss | 180.807364 |
| Final validation Wake loss | 180.807364 |
| Final reconstruction NLL | 167.730637 |
| Aggregate posterior perplexity | 20.66 |
| Hard component utilization | 27 / 32 |
| Minimum codebook variance | 119.398308 |
| Mean codebook variance | 1429.509155 |
| Maximum codebook variance | 5474.098145 |
| Best validation MI epoch | 10 |
| Best validation MI | 1.152611 nats |

## Comparison with the previous learning order

The reported final metrics match the earlier experiment using the
same configuration but updating the codebook after Wake.

This agrees with the expected parameter-gradient equivalence under
the current parameter isolation: the Gaussian codebook is excluded
from gradient optimization, and recognition parameters remain fixed
during Wake.

The reordered architecture makes the learning responsibilities
explicit and reuses recognition computations. It does not, however,
resolve the observed codebook variance expansion.

## Interpretation

The model achieves substantial categorical component utilization,
with 27 of 32 components used in hard validation assignments.

However, codebook variances remain very large. The mean variance
is approximately 1429.51, and the maximum is approximately 5474.10.

The variance expansion remains an open issue for subsequent
regularization experiments.

These results describe a single-seed, 10-epoch experiment and
should not be interpreted as evidence of general superiority.

## Artifacts

- `history.json`: experiment configuration and epoch-wise metrics.
- `plots/`: training, validation, categorical, codebook and
  generation diagnostics.
- `diagnostics/`: component-to-digit association tables.

Model checkpoints are intentionally excluded from version control.