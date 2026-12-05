# Statistical Quantization with Wake–Sleep Learning

Welcome! This repository contains a PyTorch research implementation of a generative model that combines a discrete categorical latent variable with a continuous latent variable governed by a statistical Gaussian codebook.

The project explores how statistical quantization can be integrated into Wake–Sleep learning. It includes the probabilistic model, phase-separated training, several initialization strategies, MNIST experiments, checkpoint recovery, evaluation metrics, and diagnostic visualizations.

Whether you are interested in generative modeling, variational inference, statistical quantization, or simply exploring the implementation, this README provides an introduction to the mathematical model and a practical guide to running the experiments.

## Table of contents

- [Overview](#overview)
- [Probabilistic model](#probabilistic-model)
- [Wake–Sleep learning](#wake-sleep-learning)
- [Implemented architecture](#implemented-architecture)
- [Initialization strategies](#initialization-strategies)
- [MNIST experiment configuration](#mnist-experiment-configuration)
- [Installation](#installation)
- [Getting started](#getting-started)
- [Command-line reference](#command-line-reference)
- [Checkpoints and experiment outputs](#checkpoints-and-experiment-outputs)
- [Evaluation and diagnostics](#evaluation-and-diagnostics)
- [Software architecture](#software-architecture)
- [Tests and code quality](#tests-and-code-quality)
- [Research scope](#research-scope)

## Overview

The central idea is to represent discrete structure and continuous variation jointly.

A categorical latent variable selects one of $M$ statistical codebook components. Each component defines a Gaussian distribution in a continuous latent space. An observation is then generated from the continuous latent representation.

Unlike a conventional deterministic codebook, each codebook entry represents a probability distribution rather than a single reproduction vector. This allows the model to represent both component-specific locations and uncertainty.

The implementation currently focuses on MNIST as a controlled experimental setting. The code is organized to separate the probabilistic model, objective functions, training procedure, experiment orchestration, and evaluation.

## Probabilistic model

Let $x$ denote an observation, $z\in\mathbb R^d$ a continuous latent vector, and $k\in\{1,\ldots,M\}$ a categorical latent variable.

The generative model factorizes as

$$
p_{\theta,\eta,\pi}(x,z,k)
=
p_\pi(k)\,p_\eta(z\mid k)\,p_\theta(x\mid z).
$$

The individual distributions are defined as follows.

**Categorical prior**

$$
p_\pi(k)=\pi_k,
\qquad
\sum_{k=1}^{M}\pi_k=1.
$$

The categorical probabilities are parameterized by logits and normalized using softmax. The implementation supports both a learnable and a uniform categorical prior.

**Statistical Gaussian codebook**

Each categorical component selects a diagonal Gaussian distribution:

$$
p_\eta(z\mid k)
=
\mathcal N(z;\mu_k,\Sigma_k),
$$

where

$$
\Sigma_k
=
\operatorname{diag}
\left(v_{k1},\ldots,v_{kd}\right).
$$

Here, $\mu_k\in\mathbb R^d$ denotes the component mean and $v_{kj}>0$ its variance in latent dimension $j$.

The implementation enforces positive variances using a variance floor and a softplus parameterization:

$$
v_{kj}
=
v_{\min}+\operatorname{softplus}(a_{kj}).
$$

Consequently, a codebook component represents a complete Gaussian distribution, not merely a deterministic latent vector.

**Observation model**

The decoder defines the conditional distribution

$$
p_\theta(x\mid z).
$$

For MNIST, this is a factorized Bernoulli distribution parameterized by the decoder network's output logits.

**Recognition model**

The recognition network approximates the latent posterior using

$$
q_\phi(k,z\mid x)
=
q_\phi(k\mid x)\,
q_\phi(z\mid x,k).
$$

The categorical recognition distribution predicts component probabilities, while the component-conditioned Gaussian recognition distribution predicts continuous latent means and diagonal variances.

Importantly, the recognition Gaussian parameters are learned independently of the generative codebook parameters. The two distributions are not tied.

## Wake–Sleep learning

Training alternates between a Wake phase and a Sleep phase. Each phase updates a separate group of parameters.

### Wake phase

For observations drawn from the training data, latent variables are sampled from the recognition model:

$$
(k,z)\sim q_\phi(k,z\mid x).
$$

The Wake objective minimizes the negative complete-data log density:

$$
\mathcal L_{\mathrm W}
=
-\mathbb E_{\substack{x\sim p_{\mathrm{data}}\\
(k,z)\sim q_\phi(k,z\mid x)}}
\left[
\log p_\pi(k)
+
\log p_\eta(z\mid k)
+
\log p_\theta(x\mid z)
\right].
$$

Only the generative parameters $(\theta,\eta,\pi)$ are updated. The recognition samples are treated as fixed targets during this phase.

### Sleep phase

The generative model produces synthetic training tuples:

$$
k\sim p_\pi(k),\qquad
z\sim p_\eta(z\mid k),\qquad
x\sim p_\theta(x\mid z).
$$

The recognition model is trained to recover the known latent variables:

$$
\mathcal L_{\mathrm S}
=
-\mathbb E_{\substack{k,z,x\sim
p_{\theta,\eta,\pi}}}
\left[
\log q_\phi(k\mid x)
+
\log q_\phi(z\mid x,k)
\right].
$$

Only the recognition parameters $\phi$ are updated. The generated observations and latent variables are treated as fixed targets.

### Mutual-information regularization

An optional regularization term encourages informative categorical assignments. The recognition objective becomes

$$
\mathcal L_{\mathrm{recognition}}
=
\mathcal L_{\mathrm S}
-
\beta I_q(X;K),
$$

where

$$
I_q(X;K)
=
H(\bar q(K))
-
\mathbb E_{x\sim p_{\mathrm{data}}}
\left[H(q_\phi(K\mid x))\right]
$$

and

$$
\bar q(k)
=
\mathbb E_{x\sim p_{\mathrm{data}}}
[q_\phi(k\mid x)].
$$

The coefficient $\beta$ controls the strength of the mutual-information regularization.

### Sampled and Rao–Blackwellized Wake estimation

The implementation supports two estimators for the codebook contribution to the Wake objective:

- **Sampled:** estimates the codebook contribution using sampled categorical and continuous latent variables.
- **Analytic:** computes the expectation of the Gaussian codebook log density analytically, conditional on the recognition responsibilities and Gaussian parameters.

For the analytic estimator, define

$$
r_{nk}=q_\phi(k\mid x_n),
\qquad
q_\phi(z\mid x_n,k)
=
\mathcal N(z;m_{nk},\operatorname{diag}(s_{nk}^2)).
$$

The expected codebook contribution is

$$
\mathcal L_{\mathrm{cb}}
=
\frac{1}{2B}
\sum_{n=1}^{B}
\sum_{k=1}^{M}
\sum_{j=1}^{d}
r_{nk}
\left[
\log(2\pi v_{kj})
+
\frac{s_{nkj}^{2}+(m_{nkj}-\mu_{kj})^2}
{v_{kj}}
\right].
$$

This removes sampling variance from the codebook contribution. The categorical prior and decoder contributions remain sampled, so the complete Wake objective is still stochastic.

**Objective interpretation:** the implemented Wake loss is a sampled complete-data objective. It is not an exact marginal-likelihood objective and, in general, does not provide an unbiased estimator of the marginal-likelihood gradient.

## Implemented architecture

| Component | Implementation |
|---|---|
| Statistical codebook | Categorical logits, $M$ component means, and component-wise diagonal variances |
| Generative decoder | MLP with hidden dimensions $(256,512)$ |
| Observation distribution | Factorized Bernoulli distribution |
| Recognition encoder | Shared MLP with hidden dimensions $(512,256)$ |
| Categorical recognition head | Predicts $q_\phi(k\mid x)$ |
| Conditional Gaussian heads | Predict component-conditioned means and diagonal variances |
| Combined model | `WakeSleepModel` with separate generative and recognition parameter groups |

For MNIST, observations are flattened to 784 dimensions. The decoder produces Bernoulli logits, and log probabilities are summed over the 784 pixels.

## Initialization strategies

Several initialization strategies are available to investigate the effect of initialization on learning and categorical component utilization.

| Mode | Description |
|---|---|
| `random` | Uses the standard model parameter initialization |
| `stage1` | Initializes the decoder output bias from empirical MNIST pixel means and initializes selected recognition and decoder heads |
| `pixel-bias` | Initializes the decoder output bias from empirical pixel means |
| `recognition-only` | Initializes the categorical and conditional-mean recognition heads while leaving the generative model unchanged |
| `posterior-codebook` | Initializes the statistical codebook using aggregated conditional recognition posterior moments |
| `stage2-checkpoint` | Loads a previously trained Stage 2 checkpoint as the starting point for Stage 3 |

The posterior-moment initialization estimates component-conditioned means and variances from the recognition posterior. It uses responsibility-weighted statistics and shrinkage toward global reference moments.

The Stage 2 and Stage 3 configurations require a learnable categorical prior and mutual-information weight $\beta=0.5$. The analytic Wake codebook estimator is available with Stage 2 checkpoint initialization.

These strategies are experimental choices rather than claims of universally superior initialization.

## MNIST experiment configuration

The default experiment uses the following settings:

| Setting | Value |
|---|---:|
| Dataset | MNIST |
| Training subset | 48,000 observations |
| Validation subset | 12,000 observations |
| Official test set | 10,000 observations |
| Input dimension | 784 |
| Latent dimension $d$ | 2 |
| Number of codebook components $M$ | 32 |
| Batch size | 128 |
| Default epochs | 10 |
| Optimizer | Separate Adam optimizers for Wake and Sleep |
| Learning rate | $10^{-3}$ |
| Random seed | 42 |
| DataLoader workers | 0 |
| Device | CUDA when available, otherwise CPU |

The training data use dynamic binarization. Validation and test observations use deterministic binarization so that evaluation inputs remain consistent between passes.

The training and validation subsets are derived from the official MNIST training split. The official test set is not used for optimization or checkpoint selection.

## Installation

Python 3.12 or newer is required.

Clone the repository and create a virtual environment:

```powershell
git clone https://github.com/ASchulz2/statistical-quantization-wake-sleep.git
cd statistical-quantization-wake-sleep

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The project depends on PyTorch, TorchVision, NumPy, and Matplotlib. The development dependencies include pytest and Ruff.

For GPU training, install a PyTorch build compatible with the local NVIDIA driver and CUDA environment. Otherwise, the experiment automatically uses the CPU.

The editable installation also registers the `ws-train` command.

## Getting started

If you are new to the project, the easiest way to begin is with a short experiment using the default configuration.

```powershell
ws-train --epochs 10
```

The command downloads MNIST if necessary, initializes the model, trains it, evaluates the validation data, saves checkpoints, and generates diagnostic plots.

There are three equivalent ways to start an experiment:

**Installed command**

```powershell
ws-train --epochs 10
```

**Python module**

```powershell
python -m statistical_wake_sleep.experiment --epochs 10
```

**Compatibility script**

```powershell
python .\train.py --epochs 10
```

The root-level `train.py` remains available for compatibility with earlier versions of the project. New development should use the experiment package or the installed command.

### Resuming an experiment

To continue an existing experiment, use `--resume`:

```powershell
ws-train --resume --epochs 20
```

The epoch count is the **total target number of epochs**, not the number of additional epochs. If the experiment has completed 10 epochs, this command trains another 10.

The resume operation restores model parameters, both optimizer states, trainer and global random-number-generator states, experiment history, and the training DataLoader generator state.

Exact epoch-boundary resumption is supported with the current `num_workers=0` data-loading configuration.

### Starting over

To start a fresh experiment and replace its existing checkpoint files:

```powershell
ws-train --restart --epochs 10
```

Use `--restart` deliberately: it replaces the active experiment's checkpoint and history files.

## Command-line reference

The most commonly used options are listed below.

| Option | Default | Description |
|---|---|---|
| `--epochs` | `10` | Total target number of epochs |
| `--resume` | Off | Resume from the latest checkpoint |
| `--restart` | Off | Start a fresh experiment |
| `--seed` | `42` | Random seed |
| `--batch-size` | `128` | Training batch size |
| `--data-dir` | `data` | MNIST data directory |
| `--checkpoint-root` | `checkpoints` | Root directory for experiment outputs |
| `--categorical-prior` | `learned` | `learned` or `uniform` |
| `--mutual-information-weight` | `0.0` | Regularization coefficient $\beta$ |
| `--initialization` | `random` | Initialization strategy |
| `--wake-codebook-estimator` | `sampled` | `sampled` or `analytic` |
| `--num-posterior-samples` | `2` | Posterior samples per observation during validation |
| `--download` / `--no-download` | Enabled | Allow or prevent MNIST downloads |

For the complete list of options and descriptions:

```powershell
ws-train --help
```

### Example: recognition-only initialization

```powershell
ws-train --initialization recognition-only --epochs 20
```

### Example: posterior-moment codebook initialization

```powershell
ws-train `
    --initialization posterior-codebook `
    --mutual-information-weight 0.5 `
    --codebook-warmup-checkpoint "checkpoints/mnist_ws_seed42_mi_0p5_init_recognition_only/best_mutual_information.pt" `
    --codebook-shrinkage-strength 10 `
    --epochs 20
```

### Example: Stage 3 with sampled Wake codebook estimation

```powershell
ws-train `
    --initialization stage2-checkpoint `
    --mutual-information-weight 0.5 `
    --wake-codebook-estimator sampled `
    --stage2-checkpoint "checkpoints/mnist_ws_seed42_mi_0p5_init_posterior_codebook/best_mutual_information.pt" `
    --epochs 20
```

### Example: Stage 3 with analytic Wake codebook estimation

```powershell
ws-train `
    --initialization stage2-checkpoint `
    --mutual-information-weight 0.5 `
    --wake-codebook-estimator analytic `
    --stage2-checkpoint "checkpoints/mnist_ws_seed42_mi_0p5_init_posterior_codebook/best_mutual_information.pt" `
    --epochs 20
```

The configuration dataclasses validate incompatible combinations before training starts.

## Checkpoints and experiment outputs

Each experiment receives its own directory under the checkpoint root. For example, the default configuration produces:

```text
checkpoints/
└── mnist_ws_seed42/
    ├── latest.pt
    ├── best.pt
    ├── best_mutual_information.pt
    ├── history.json
    ├── plots/
    └── diagnostics/
```

The checkpoint files have distinct purposes:

- `latest.pt` stores the most recently completed epoch and the state required for resumption.
- `best.pt` stores the checkpoint with the lowest validation Wake loss.
- `best_mutual_information.pt` stores the checkpoint with the highest validation mutual information.
- `history.json` stores the experiment configuration, per-epoch training and validation metrics, and best-checkpoint information.

The `plots/` directory contains the generated figures, while `diagnostics/` contains component-to-digit association tables.

Experiment directories are created automatically. The `--checkpoint-root` option allows you to keep different runs separate, for example:

```powershell
ws-train --epochs 1 --checkpoint-root .\smoke_test
```

The `checkpoints/` directory and root-level `data/` directory are excluded from version control. The Python data-loading package under `src/statistical_wake_sleep/data/` is part of the source code and is version-controlled.

## Evaluation and diagnostics

Validation evaluation reports the Monte Carlo validation Wake loss and reconstruction negative log likelihood, using posterior samples from $q_\phi(k,z\mid x)$.

Additional diagnostics include:

- Mean conditional categorical entropy.
- Aggregate posterior entropy and perplexity.
- Hard component assignments and component utilization.
- Prior entropy and prior perplexity.
- Mutual information $I_q(X;K)$.
- The divergence $D_{\mathrm{KL}}(\bar q(K)\Vert p_\pi(K))$.
- Minimum, mean, and maximum codebook variances.

The validation Wake loss is not a marginal log likelihood. The reconstruction NLL is based on posterior latent samples and should not be interpreted as an exact marginal data likelihood either.

### Generated figures

The plotting pipeline produces the following figures in the experiment's `plots/` directory:

1. `training_losses.png` — training Wake and Sleep losses.
2. `validation_metrics.png` — validation losses and reconstruction metrics.
3. `categorical_diagnostics.png` — posterior/prior perplexity and information diagnostics.
4. `codebook_variances.png` — component variance statistics.
5. `component_assignments.png` — hard component assignment counts.
6. `component_usage_heatmaps.png` — component-use diagnostics across training.
7. `reconstructions_best_epoch_XX.png` — validation inputs and decoder probabilities from posterior samples.
8. `generations_prior_best_epoch_XX.png` — Bernoulli samples from the complete learned prior model.
9. `generations_componentwise_best_epoch_XX.png` — balanced Bernoulli samples from each component, bypassing the categorical prior.
10. `prior_generation_comparison_best_epoch_XX.png` — Bernoulli draws paired with decoder probabilities for the same latent samples.
11. `component_mean_decodings_best_epoch_XX.png` — decoder probabilities at each component mean $z=\mu_k$.
12. `component_probabilities_best_epoch_XX.png` — component-balanced latent samples decoded as probabilities, without Bernoulli pixel sampling.
13. `codebook_gaussians_best_epoch_XX.png` — two-dimensional component means, covariance contours, and prior weights.

Additional generation plots are produced for the best-mutual-information checkpoint.

The component-balanced figures are diagnostic views of individual components, not samples from the complete prior distribution. In the Gaussian map, the ellipses represent the 68.3% probability contours of the two-dimensional diagonal Gaussians; they are not coordinate-wise one-standard-deviation intervals.

To regenerate the history plots and sample visualizations from an already completed experiment without performing additional training, resume with the existing total epoch count:

```powershell
ws-train --resume --epochs 10
```

## Software architecture

The project separates model definitions, probability objectives, training, experiment orchestration, and evaluation.

```text
statistical-quantization-wake-sleep/
├── src/statistical_wake_sleep/
│   ├── data/
│   │   └── ...                 # MNIST datasets and data loaders
│   ├── evaluation/
│   │   └── ...                 # Metrics, associations, and visualizations
│   ├── experiment/
│   │   ├── __init__.py
│   │   ├── __main__.py         # Python module entrypoint
│   │   ├── artifacts.py        # Plots and diagnostic exports
│   │   ├── cli.py              # Command-line interface
│   │   ├── config.py           # Experiment settings and options
│   │   ├── factory.py          # Data, model, and trainer construction
│   │   ├── paths.py            # Experiment output paths
│   │   ├── reporting.py        # Metrics and history reporting
│   │   ├── runner.py            # Training, validation, and checkpointing
│   │   └── state.py             # Experiment history and best-model state
│   ├── models/
│   │   └── ...                 # Codebook, decoder, recognition and generative models
│   ├── objectives/
│   │   └── ...                 # Wake and Sleep objectives
│   ├── training/
│   │   └── ...                 # Alternating Wake–Sleep trainer
│   ├── checkpointing.py        # Resumable checkpoint serialization
│   ├── config.py               # Training configuration
│   ├── initialization.py       # Initialization and warm-start procedures
│   └── reproducibility.py      # Random seed setup
├── tests/
│   └── ...                     # Automated tests
├── results/                    # Selected experiment results
├── checkpoints/                # Local checkpoints (git-ignored)
├── data/                        # Downloaded datasets (git-ignored)
├── train.py                     # Backward-compatible entrypoint
├── pyproject.toml
└── README.md
```

The experiment package uses a small set of focused modules:

| Module | Responsibility |
|---|---|
| `config.py` | Validated, immutable experiment settings and options |
| `paths.py` | Consistent paths for checkpoints, history, plots, and diagnostics |
| `state.py` | Validation history and best-checkpoint tracking |
| `factory.py` | Reproducible construction of data, model, and trainer |
| `runner.py` | Training loop, validation, checkpointing, and resumption |
| `reporting.py` | Metric reporting and history serialization |
| `artifacts.py` | Evaluation plots and component-digit diagnostic tables |
| `cli.py` | Argument parsing and command-line execution |
| `__main__.py` | Enables `python -m statistical_wake_sleep.experiment` |

This structure keeps experiment orchestration separate from the underlying model and training implementation. It also makes individual responsibilities easier to test and maintain.

## Tests and code quality

Run the automated test suite from the repository root:

```powershell
python -m pytest -q
```

Run static checks with Ruff:

```powershell
ruff check src tests train.py
```

The tests cover probability densities and sampling, model interfaces, Wake/Sleep objective values and gradient ownership, training behavior, initialization, checkpoint resumption, evaluation metrics, artifact generation, and command-line behavior.

## Research scope

This repository is an experimental implementation of the described categorical–Gaussian Wake–Sleep model.

It is not a claim that the broad combination of discrete and continuous latent variables, Gaussian-mixture priors, statistical quantization, or Wake–Sleep learning is itself novel.

The current MNIST configuration provides an initial implementation and diagnostic baseline. Claims about model quality, component specialization, or comparative performance require controlled experiments, suitable baselines, and repeated runs.

The intention is to provide a transparent and reproducible foundation for investigating the integration of statistical quantization into Wake–Sleep learning.