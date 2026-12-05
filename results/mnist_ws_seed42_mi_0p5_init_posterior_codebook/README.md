@'
# MNIST: Posterior-Moment Codebook Initialization

## Experiment configuration

| Setting | Value |
|---|---:|
| Dataset | MNIST |
| Training / validation split | 48,000 / 12,000 |
| Random seed | 42 |
| Categorical components M | 32 |
| Continuous latent dimension d | 2 |
| Batch size | 128 |
| Learning rate | 1e-3 |
| Training epochs | 20 |
| Categorical prior | Learned |
| Mutual-information weight beta | 0.5 |
| Initialization | Posterior-moment codebook |
| Codebook shrinkage strength | 10 |

## Initialization procedure

The experiment uses a recognition-only warm-up model initialized
with small categorical and conditional-mean recognition heads.
The warm-up was trained using mutual-information regularization.

The Stage 1 checkpoint was selected by validation mutual information:
epoch 19, approximately 2.4864 nats.

Stage 2 initializes the generative statistical codebook by matching
the first two moments of the aggregated conditional recognition
posterior. Responsibility-weighted component means and variances
are shrunk towards global posterior statistics. The categorical
prior, decoder, and recognition parameters are not reinitialized.

The Stage 2 model was trained for 20 epochs.

## Checkpoint selection

Two checkpoints are retained locally:

- `best.pt`: lowest validation Wake loss, epoch 14.
- `best_mutual_information.pt`: highest validation mutual information,
  epoch 19.

These are different selection criteria and are evaluated separately.

## Selected results

| Metric | Result |
|---|---:|
| Best validation Wake epoch | 14 |
| Best validation Wake loss | 183.6891 |
| Best validation MI epoch | 19 |
| Best validation MI | 3.3816 nats |
| Final validation MI | 3.3773 nats |
| Final aggregate posterior perplexity | 31.64 |
| Final hard component utilization | 32 / 32 |
| Final reconstruction NLL | 168.3430 |

For 32 categorical components, the upper bound on mutual information
is ln(32), approximately 3.4657 nats.

The final validation mutual information is therefore close to this
bound. These results describe the complete Stage 2 training procedure,
including both posterior-moment initialization and continued
mutual-information-regularized Wake-Sleep learning.

## Validation diagnostics

The `diagnostics/` directory contains the component-digit contingency
tables for the 12,000-observation validation split.

Assignments are obtained by taking the most probable recognition
component for each observation. The digit labels are used only for
post-hoc analysis, not for model training or initialization.

The CSV files contain raw component-digit counts and the conditional
digit proportions p(digit | component).

## Plots

The `plots/` directory contains:

- Training losses and validation metrics.
- Categorical posterior and prior diagnostics.
- Codebook variance and component utilization plots.
- Component assignment and usage heatmaps.
- Reconstructions and prior generations.
- Component-wise generations and component-mean decodings.
- Generation comparisons for the best-Wake and best-MI checkpoints.
- Two-dimensional statistical codebook Gaussian visualizations.

## Files and reproducibility

`history.json` contains the experiment configuration and per-epoch
training and validation metrics.

The model checkpoints remain in the local, Git-ignored `checkpoints/`
directory. They are intentionally not included in this results archive.

The experiment was implemented in the repository
`ASchulz2/statistical-quantization-wake-sleep`.
'@ | Set-Content "$dst\README.md" -Encoding UTF8