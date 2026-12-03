# Statistical Quantization with Wake--Sleep Learning

A PyTorch research implementation of a generative model that combines a finite categorical latent variable with a continuous latent variable whose conditional distribution is selected by the categorical state. The repository provides the model, phase-separated Wake--Sleep training, MNIST experiments, checkpointing, evaluation metrics, and diagnostic visualizations.

## Probabilistic model

The generative model is

\[
 p_{\theta,\eta,\pi}(x,z,k)
 = p_\pi(k)\,p_\eta(z\mid k)\,p_\theta(x\mid z),
\]

where:

- \(k\in\{1,\ldots,M\}\) is a categorical component index;
- \(z\in\mathbb{R}^{d}\) is a continuous latent vector;
- \(p_\pi(k)\) is a learnable categorical prior;
- \(p_\eta(z\mid k)\) is a component-specific diagonal Gaussian;
- \(p_\theta(x\mid z)\) is the conditional observation model.

The statistical codebook is parameterized by component means and positive diagonal variances,

\[
 p_\eta(z\mid k)=\mathcal N(z;\mu_k,\Sigma_k),\qquad
 \Sigma_k=\operatorname{diag}(\sigma_{k,1}^2,\ldots,\sigma_{k,d}^2),
\]

with a variance floor enforced through a softplus parameterization. The categorical prior is parameterized by trainable logits and normalized with softmax. Thus, a component identifies a continuous Gaussian distribution, not just a deterministic reproduction vector.

The recognition model approximates the latent posterior using the factorization

\[
 q_\phi(k,z\mid x)=q_\phi(k\mid x)\,q_\phi(z\mid x,k).
\]

Its conditional Gaussian parameters are predicted by a recognition network and are not tied to the generative codebook parameters.

## Wake--Sleep learning

Each training step performs one Wake update followed by one Sleep update.

**Wake phase.** For a minibatch of real observations, the recognition model samples \((k,z)\sim q_\phi(k,z\mid x)\). The negative generative complete-data log density is minimized, updating only the generative parameters \((\theta,\eta,\pi)\).

**Sleep phase.** The generative model samples synthetic tuples \((k,z,x)\) from \(p_\pi(k)p_\eta(z\mid k)p_\theta(x\mid z)\). The recognition model is trained to recover the known latent targets, updating only \(\phi\).

The sampled tuples are treated as fixed targets in their respective phases. The implementation uses separate Adam optimizers and explicit gradient isolation in the objective functions. The Wake loss is a sampled complete-data objective; it is **not** an exact marginal-likelihood objective or, in general, an unbiased estimator of its gradient.

## Implemented architecture

| Component | Implementation |
|---|---|
| Statistical codebook | Learnable categorical logits, \(M\) component means, and component-wise diagonal variances |
| Generative decoder | MLP with hidden dimensions \((256,512)\), producing Bernoulli logits for the observation |
| Recognition encoder | Shared MLP with hidden dimensions \((512,256)\) |
| Categorical recognition head | Predicts \(q_\phi(k\mid x)\) over all \(M\) components |
| Conditional Gaussian heads | Predict component-conditioned means and diagonal variances for \(q_\phi(z\mid x,k)\) |
| Combined model | `WakeSleepModel` groups the generative and recognition models while keeping their parameter sets separate |

For MNIST, observations are flattened to 784 dimensions. The decoder defines a factorized Bernoulli observation distribution, and its log probabilities are summed over the 784 pixels.

## MNIST experiment configuration

The default experiment in `train.py` uses the following settings:

| Setting | Value |
|---|---:|
| Dataset | MNIST |
| Official training-set split | 48,000 training / 12,000 validation |
| Official test set | 10,000 observations; not used for model selection |
| Input dimension | 784 |
| Latent dimension \(d\) | 2 |
| Number of codebook components \(M\) | 32 |
| Batch size | 128 |
| Epochs | 10 |
| Optimizer | Separate Adam optimizers for Wake and Sleep |
| Learning rate | \(10^{-3}\) |
| Random seed | 42 |
| DataLoader workers | 0 |
| Device | CUDA when available, otherwise CPU |

The training data use dynamic binarization. Validation and test observations use deterministic binarization so that evaluation inputs do not change between passes. The split and data-loader random generators are seeded. The current training script evaluates on the validation split; it constructs the test loader but does not use the test set for optimization or checkpoint selection.

## Installation

Python 3.12 or newer is required. From the repository root, create and activate a virtual environment and install the project with its development dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The project depends on PyTorch, TorchVision, NumPy, and Matplotlib. For GPU training, install a PyTorch build compatible with the local NVIDIA driver and CUDA environment; otherwise, the training script automatically uses the CPU.

## Training

Start a fresh experiment:

```powershell
python .\train.py --restart --epochs 10
```

Resume from the latest completed epoch, specifying the total target epoch count:

```powershell
python .\train.py --resume --epochs 10
```

The `--restart` option replaces the active checkpoint and history files. The `--resume` option restores model parameters, both optimizer states, trainer and global random-number-generator states, training history, and the training DataLoader generator state. Exact epoch-boundary resumption is supported with the current `num_workers=0` data-loading configuration.

## Checkpoints and experiment outputs

The training script writes local experiment files to:

```text
checkpoints/
└── mnist_ws_seed42/
    ├── latest.pt
    ├── best.pt
    ├── history.json
    └── plots/
```

- `latest.pt` stores the most recently completed epoch.
- `best.pt` stores the checkpoint with the lowest validation Wake loss.
- `history.json` stores the experiment configuration, per-epoch training and validation metrics, and best-checkpoint information.
- `plots/` contains the diagnostic figures generated from the best checkpoint.

The `checkpoints/` directory and the root-level `data/` directory used for downloaded MNIST files are excluded from version control. The Python data-loading package under `src/statistical_wake_sleep/data/` is part of the source code and is version-controlled.

## Evaluation and diagnostics

Validation evaluation reports the Monte Carlo validation Wake loss and reconstruction negative log likelihood, using posterior samples from \(q_\phi(k,z\mid x)\). It also reports:

- mean conditional categorical entropy and aggregate-posterior entropy/perplexity;
- hard component assignments and component utilization;
- prior entropy and prior perplexity;
- the mutual information diagnostic \(I_q(X;K)=H(\bar q(K))-\mathbb E_x[H(q_\phi(K\mid x))]\);
- \(D_{\mathrm{KL}}(\bar q(K)\Vert p_\pi(K))\);
- minimum, mean, and maximum codebook variances.

The validation Wake loss is not a marginal log likelihood. The reported reconstruction NLL is based on posterior latent samples and should not be interpreted as an exact marginal data likelihood either.

The plotting pipeline produces the following figures in `checkpoints/mnist_ws_seed42/plots/`:

1. `training_losses.png` — training Wake and Sleep losses.
2. `validation_metrics.png` — validation losses and reconstruction metrics.
3. `categorical_diagnostics.png` — posterior/prior perplexity and information diagnostics.
4. `codebook_variances.png` — component variance statistics.
5. `component_assignments.png` — hard component assignment counts.
6. `component_usage_heatmaps.png` — component-use diagnostics across training.
7. `reconstructions_best_epoch_XX.png` — validation inputs and decoder probabilities from posterior samples.
8. `generations_prior_best_epoch_XX.png` — Bernoulli samples from the complete learned prior model.
9. `generations_componentwise_best_epoch_XX.png` — balanced Bernoulli samples from each component; this bypasses the categorical prior.
10. `prior_generation_comparison_best_epoch_XX.png` — Bernoulli draws paired with decoder probabilities for the same latent samples.
11. `component_mean_decodings_best_epoch_XX.png` — decoder probabilities at each component mean \(z=\mu_k\).
12. `component_probabilities_best_epoch_XX.png` — component-balanced latent samples decoded as probabilities, without Bernoulli pixel sampling.
13. `codebook_gaussians_best_epoch_XX.png` — two-dimensional component means, covariance contours, and prior weights.

The component-balanced figures are diagnostic views of individual components, not samples from the complete prior distribution. In the Gaussian map, the ellipses represent the 68.3% probability contours of the two-dimensional diagonal Gaussians; they are not coordinate-wise one-standard-deviation intervals.

To regenerate history plots and sample visualizations from an already completed checkpoint without performing additional training, run:

```powershell
python .\train.py --resume --epochs 10
```

## Tests and code quality

Run the automated test suite and static checks from the repository root:

```powershell
python -m pytest -q
ruff check src tests train.py
```

The tests cover probability densities and sampling, model interfaces, Wake/Sleep objective values and gradient ownership, training behavior, checkpoint resumption, evaluation metrics, and visualization output.

## Project layout

```text
statistical-quantization-wake-sleep/
├── src/statistical_wake_sleep/
│   ├── data/                 # MNIST datasets and data loaders
│   ├── evaluation/           # Metrics and visualization routines
│   ├── models/               # Codebook, decoder, recognition and generative models
│   ├── objectives/           # Wake and Sleep objectives
│   ├── training/             # Alternating trainer
│   ├── checkpointing.py      # Resumable checkpoints
│   ├── config.py             # Training configuration
│   └── reproducibility.py    # Random seed setup
├── tests/
├── results/                  # Selected experiment history and figures
├── checkpoints/              # Local checkpoints (git-ignored)
├── data/                     # Downloaded datasets (git-ignored)
├── train.py
├── pyproject.toml
└── README.md
```

## Research scope

This repository is an experimental implementation of the stated categorical--Gaussian Wake--Sleep model. It is not a claim that the broad combination of discrete and continuous latents, Gaussian-mixture priors, or Wake--Sleep learning is itself novel. The current MNIST configuration is a first implementation and diagnostic baseline; conclusions about model quality or comparative performance require controlled experiments and appropriate baselines.
