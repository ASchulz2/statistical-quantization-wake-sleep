# Statistical Quantization with Wake–Sleep Learning

Welcome! This repository is a PyTorch research implementation of a generative model that combines a categorical latent variable with a continuous latent variable governed by a statistical Gaussian codebook.

The project investigates how statistical quantization can be integrated into Wake–Sleep learning. MNIST and Fashion-MNIST provide controlled 28×28 grayscale experiments; an experimental native RGB CIFAR-10 pipeline extends the convolutional model to 32×32 color images.

If you are new to the repository, begin with the probabilistic model below, then follow the installation and **Getting started** sections to run your first experiment. You do not need to understand every implementation detail before trying the code.

## Contents

- [At a glance](#at-a-glance)
- [Probabilistic model](#probabilistic-model)
- [Independent spatial-grid and codebook sizes](#independent-spatial-grid-and-codebook-sizes)
- [Shared spatial latent field](#shared-spatial-latent-field)
- [Wake–Sleep learning](#wakesleep-learning)
- [Implementation](#implementation)
- [Reconstruction warm-up](#reconstruction-warm-up)
- [MNIST experiment](#mnist-experiment)
- [Reference experiment: stratified Sleep on MNIST](#reference-experiment-stratified-sleep-on-mnist)
- [Installation](#installation)
- [Getting started](#getting-started)
- [Command-line options](#command-line-options)
- [Native RGB CIFAR-10 (experimental)](#native-rgb-cifar-10-experimental)
- [Fashion-MNIST PixelCNN comparison](#fashion-mnist-pixelcnn-comparison)
- [Spatial statistical codebook](#spatial-statistical-codebook)
- [Checkpoints and outputs](#checkpoints-and-outputs)
- [Evaluation and diagnostics](#evaluation-and-diagnostics)
  - [Spatial position-resolved diagnostics](#spatial-position-resolved-diagnostics)
- [Project structure](#project-structure)
- [Tests and code quality](#tests-and-code-quality)
- [Research scope](#research-scope)

## At a glance

- **Model:** a joint discrete–continuous latent-variable generative model.
- **Codebook:** $M$ component-specific diagonal Gaussian distributions, shared across spatial positions.
- **Optional shared latent:** a spatial diagonal-Gaussian field $u$ that conditions both the categorical prior and observation decoder.
- **Network architectures:** MLP defaults, with convolutional recognition encoders, Bernoulli decoders, and an RGB discretized mixture-of-logistics decoder.
- **Learning:** alternating Wake and Sleep updates with separate generative and recognition parameter groups.
- **Wake estimator:** sampled, analytic, or disabled Gaussian codebook contribution.
- **Codebook optimization:** gradient-based or online responsibility-weighted moment updates.
- **Sleep sampling:** standard prior sampling or stratified component sampling with importance correction.
- **Sleep objectives:** categorical and conditional-Gaussian posterior NLLs, with optional differentiable aggregate moment matching.
- **Sleep diagnostics:** EMA comparisons between generated codebook moments and recognition-recovered moments.
- **Optional regularization:** mutual-information regularization of categorical assignments.
- **Datasets:** MNIST and Fashion-MNIST use dynamic/fixed Bernoulli binarization; CIFAR-10 retains native 8-bit RGB values without binarization.
- **Experiment support:** reconstruction warm-up, checkpoint selection, resumable training, metrics, CSV diagnostics, and plots.


## Probabilistic model

Let $x$ denote a flattened image observation, $z\in\mathbb{R}^{d}$ a continuous latent vector, and $k\in\{1,\ldots,M\}$ a categorical latent variable. MNIST and Fashion-MNIST use binary observations, whereas CIFAR-10 uses 8-bit RGB intensities mapped to the 256-level grid in $[-1,1]$.

The generative model factorizes as

```math
p_{\theta,\eta,\pi}(x,z,k)
=
p_\pi(k)\,p_\eta(z\mid k)\,p_\theta(x\mid z).
```

For spatial experiments, an optional shared continuous field $u$ extends the
joint model to

$
p_{\omega,\pi,\eta,\theta}(u,k,z,x)
=
p_\omega(u)\,p_\pi(k\mid u)\,p_\eta(z\mid k)\,p_\theta(x\mid z,u).
$

The recognition model then represents

$
q_\phi(u,k,z\mid x)
=q_\phi(u\mid x)\prod_{s=1}^{S}q_\phi(k_s\mid x,u)q_\phi(z_s\mid x,u,k_s).
$

Here $S=H_gW_g$ is the number of grid positions, $M$ is the number of
categorical codebook components at each position, and $D$ is `latent_dim`.
The shared Gaussian mean, diagonal variance, and sample have shape
`[B,H_g,W_g,D]`; they have no component dimension. The unchanged statistical
codebook has means and variances of shape `[M,D]`, while the conditional
recognition Gaussian parameters have shape `[B,S,M,D]`.

The initial shared prior is an i.i.d. standard normal,
$p_\omega(u)=\prod_{s,j}\mathcal{N}(u_{s,j};0,1)$.

### Categorical prior

The categorical prior selects a codebook component:

```math
p_\pi(k)=\pi_k,
\qquad
\sum_{k=1}^{M}\pi_k=1.
```

The probabilities are represented by logits and normalized with softmax when the prior is learnable. A uniform prior is also supported.

### Statistical Gaussian codebook

Each component defines a diagonal Gaussian distribution:

```math
p_\eta(z\mid k)
=
\mathcal{N}(z;\mu_k,\Sigma_k),
\qquad
\Sigma_k
=
\mathrm{diag}(v_{k1},\ldots,v_{kd}).
```

Here, $\mu_k\in\mathbb{R}^{d}$ is the component mean and $v_{kj}>0$ is its variance in latent dimension $j$. Positivity is enforced by

```math
v_{kj}
=
v_{\min}+\mathrm{softplus}(a_{kj}).
```

A codebook entry therefore represents a probability distribution rather than a single deterministic reproduction vector.

### Observation model

The observation distribution depends on the dataset.

For MNIST and Fashion-MNIST, the decoder is a factorized Bernoulli distribution parameterized by output logits:

```math
p_\theta(x\mid z)
=
\prod_{i=1}^{D}
\mathrm{Bernoulli}
\bigl(x_i;\sigma(f_\theta(z)_i)\bigr).
```

For native RGB CIFAR-10, the decoder instead parameterizes a discretized mixture of logistics at each pixel. The default uses $K=5$ mixture components. Mixture weights and channel-conditioned logistic parameters are predicted for every pixel; the RGB channels are coupled within each pixel through the channel coefficients. The pixel likelihood is a mixture over the channel-joint logistic mass, and the image log likelihood sums the per-pixel log probabilities. This observation model does not impose an autoregressive dependency between image pixels.

The CIFAR-10 input transform maps each 8-bit channel value $u\in\{0,\ldots,255\}$ to $2u/255-1$. No binarization or random dequantization is applied. The DML decoder returns a log probability mass for the quantized image.

For MNIST and Fashion-MNIST, the default decoder is an MLP. An optional convolutional decoder can be
selected with `--decoder-architecture conv`. It projects each latent vector
to a $64\times7\times7$ feature map, upsamples the feature map with a
transposed convolution, optionally applies same-resolution 3x3 refinement
convolutions, and uses a final transposed convolution to produce a
$1\times28\times28$ image. It returns the flattened 784 Bernoulli logits
expected by the likelihood and training objectives. The statistical
codebook and Wake–Sleep objectives are unchanged. The convolutional decoder
requires a single-channel $28\times28$ observation, which is shared by MNIST
and Fashion-MNIST. Its per-pixel output bias also preserves the existing
pixel-frequency output-bias initialization strategies.

### Recognition model

The recognition model approximates the latent posterior using

```math
q_\phi(k,z\mid x)
=
q_\phi(k\mid x)\,q_\phi(z\mid x,k).
```

The categorical head predicts component probabilities. Component-conditioned Gaussian heads predict a mean vector and diagonal variances for each component. The recognition distributions and the generative codebook are parameterized independently; their Gaussian parameters are not tied.

The default recognition encoder is an MLP with hidden dimensions $(512,256)$. An optional convolutional image encoder can be selected with `--recognition-architecture conv`. It reshapes the flattened observation to a single-channel $28\times28$ image, applies two stride-two convolutional layers (channels $1\to32\to64$), and flattens the resulting $64\times7\times7$ feature map before the configurable dense feature head. The existing categorical and component-conditioned Gaussian heads are shared by both encoder architectures, so the posterior interface is unchanged. The convolutional encoder requires flattened observation dimension of 784.

The recognition encoder and generative decoder architectures are configured independently. Either network can remain an MLP while the other is convolutional, or both can use their convolutional implementation.

For global codebooks, the legacy convolutional architectures retain their configurable convolution counts:
- `--recognition-conv-layers` controls the global-latent recognition encoder.
- `--decoder-conv-layers` controls the global-latent decoder trunk.

For spatial codebooks, convolutional recognition and generation use mirrored, **non-residual multiscale pyramids**. The spatial latent grid is the actual bottleneck of recognition and the starting resolution of generation. Intermediate scales are halved; a final target-sized transition reaches the exact requested grid, including for non-power-of-two grid sizes. Generation follows the same scale sequence in reverse. The two networks have independent parameters and no recognition-to-generation skip connections.

The spatial pyramid is configured with the following command-line options:
- `--recognition-conv-channels` and `--decoder-conv-channels` set one channel width per spatial scale. Recognition lists widths from image resolution to the latent bottleneck; decoder lists widths from the bottleneck to image resolution.
- `--recognition-convs-per-scale` and `--decoder-convs-per-scale` set the number of plain convolutions within each scale block.
- `--recognition-conv-kernel-size` and `--decoder-conv-kernel-size` set the odd convolution kernel sizes.
- `--recognition-downsampling-mode {strided_conv,max_pool}` selects the encoder's downsampling operation.
- `--decoder-upsampling-mode {nearest,bilinear}` selects the decoder's interpolation mode.

The default channel schedule doubles with depth up to 128 channels and is reversed for generation. All architecture settings are recorded in experiment metadata and used when reconstructing models from checkpoints. The PixelCNN categorical prior has its own independent depth setting, `--prior-layers`.

For a 32×32 CIFAR-10 image and a 4×4 latent grid, the default spatial channel schedules are recognition `32 64 128 128` and decoder `128 128 64 32`. To customize the complete spatial pyramid:

```powershell
python -m statistical_wake_sleep.experiment --dataset CIFAR10 --spatial-grid-size 4 --recognition-conv-channels 32 64 128 128 --decoder-conv-channels 128 128 64 32 --recognition-convs-per-scale 2 --decoder-convs-per-scale 1 --recognition-conv-kernel-size 3 --decoder-conv-kernel-size 3 --recognition-downsampling-mode strided_conv --decoder-upsampling-mode nearest --epochs 10
```

## Independent spatial-grid and codebook sizes

For a spatial codebook, the number of categorical components $M$ is independent
of the number of latent grid positions $N$. The command-line option
`--num-components M` sets the number of shared Gaussian codebook entries and
the number of categories predicted at every spatial position. The option
`--spatial-grid-size G` sets a square $G\times G$ latent grid, so
$N=G^2$. The default grid is the image size after two factor-two reductions:
$7\times7$ for 28×28 grayscale images and $8\times8$ for CIFAR-10. Other
grid sizes are also supported when they fit the image geometry. The spatial
pyramid halves intermediate scales where possible and makes a final
target-sized transition to the exact $G\times G$ bottleneck.

For example, the following CIFAR-10 configuration uses 32 categorical
components at each of 25 latent positions:

```powershell
python -m statistical_wake_sleep.experiment `
    --dataset CIFAR10 `
    --num-components 32 `
    --spatial-grid-size 5 `
    --categorical-prior pixelcnn
```

The recognition pyramid terminates at the requested latent grid before
producing position-wise categorical logits and component-conditioned
Gaussian parameters. PixelCNN models a map with $G^2$ positions and $M$
categories per position. The spatial generative decoder accepts the
corresponding $G^2$ latent vectors, projects them at that exact grid size,
and upsamples through the reverse spatial-scale sequence to the image
resolution. No residual additions or recognition-to-generation skip
connections are used in these spatial pyramids. The observation geometry and
DMoL output remain 32×32 RGB, with $10K$ parameter channels for $K$ logistic
mixtures. The same geometry interface is used by spatial Bernoulli decoders.

Default MNIST/Fashion-MNIST (49 components on a 7×7 grid) and CIFAR-10
(64 components on an 8×8 grid) retain their established checkpoint paths.
Non-default component/grid combinations are recorded in experiment metadata
and receive distinct checkpoint directories. Checkpoint-based generation
reconstructs both values from that metadata.

## Wake–Sleep learning

Training alternates between two phases. The Wake phase updates the generative model, while the Sleep phase updates the recognition model.

### Wake phase

For an observation $x$ from the training data, latent variables are sampled from the recognition model:

```math
(k,z)\sim q_\phi(k,z\mid x).
```

The sampled Wake objective is the negative complete-data log density:

```math
\mathcal{L}_{\mathrm{W}}
=
-\mathbb{E}_{\substack{x\sim p_{\mathrm{data}}\\
(k,z)\sim q_\phi(k,z\mid x)}}
\left[
\log p_\pi(k)
+
\log p_\eta(z\mid k)
+
\log p_\theta(x\mid z)
\right].
```

Only the generative parameters $(\theta,\eta,\pi)$ are updated. Recognition samples are treated as fixed targets in this phase.

### Sleep phase

The generative model produces synthetic training tuples:

```math
k\sim p_\pi(k),
\qquad
z\sim p_\eta(z\mid k),
\qquad
x\sim p_\theta(x\mid z).
```

The recognition model is trained to recover the latent variables used to generate each observation:

```math
\mathcal{L}_{\mathrm{S}}
=
-\mathbb{E}_{\substack{k,z,x\sim p_{\theta,\eta,\pi}}}
\left[
\log q_\phi(k\mid x)
+
\log q_\phi(z\mid x,k)
\right].
```

Only the recognition parameters $\phi$ are updated in this phase. Generated observations and latent variables are treated as fixed targets.

When the shared spatial latent is enabled, both phases include it explicitly.
Wake samples $u\sim q_\phi(u\mid x)$, then samples $k,z$ conditional on $u$;
the generative terms include $\log p_\omega(u)$, $\log p_\pi(k\mid u)$,
and $\log p_\theta(x\mid z,u)$. Sleep samples $u,k,z,x$ from the complete
generative joint and trains all three recognition factors, including
$-\log q_\phi(u\mid x)$. The shared field is never silently discarded by
the joint sampling or density APIs.

### Aggregate moment matching

An optional batch-level penalty also matches the component-wise aggregate moments
of the recognition conditional Gaussians to the generator codebook. Let
$A$ be the number of generated component assignments, indexed by
$a=1,\ldots,A$. For a spatial codebook, each assignment is an image-position
pair. Write $k_a$ for its generated component and $x_a$ for the associated
observation, with the position-specific recognition head understood. For
each represented component $k$, let $n_k$ be its number of assignments.

$$
\begin{aligned}
n_k
&= \sum_{a=1}^{A}\mathbf{1}\{k_a=k\}, \\
\widehat{\mu}^{\mathrm{rec}}_k
&= \frac{1}{n_k}
   \sum_{a=1}^{A}\mathbf{1}\{k_a=k\}m_\phi(x_a,k), \\
\widehat{v}^{\mathrm{rec}}_k
&= \frac{1}{n_k}
   \sum_{a=1}^{A}\mathbf{1}\{k_a=k\}
   \left(u_\phi(x_a,k)+m_\phi(x_a,k)^2\right)
   -\left(\widehat{\mu}^{\mathrm{rec}}_k\right)^2.
\end{aligned}
$$

The squares of vector-valued means are interpreted elementwise.
The moment-matching loss is

$$
\begin{aligned}
\mathcal{L}_{\mathrm{MM}}
&= \sum_{k\in\mathcal{K}_B}\omega_k
\Big[
\left\|\widehat{\mu}^{\mathrm{rec}}_k-\mu_k\right\|_2^2 \\
&\qquad\quad
+ \lambda_v
\left\|\widehat{v}^{\mathrm{rec}}_k-v_k\right\|_2^2
\Big].
\end{aligned}
$$

where $\mathcal{K}_B$ contains the components represented in the current
batch. For a global codebook, $A=B$; for a spatial codebook, $A=BN$. For standard factorized
prior sampling, the inclusion probability of component $k$ is
$\rho_k=1-(1-\pi_k)^A$ and the weight is $\omega_k=\pi_k/\rho_k$ for
represented components and zero otherwise. This inclusion correction
estimates the full prior-weighted sum without renormalizing the observed
subset. For stratified sampling, $\omega_k=\pi_k$ when $A\geq M$; when
$A<M$, the uniform subset design gives $\omega_k=(M/A)\pi_k$ for represented
components. For the PixelCNN joint prior, empirical component frequencies
$n_k/A$ provide the weights because no single factorized component marginal
is defined. The outer coefficient $\lambda_{\mathrm{MM}}$
is controlled by **--sleep-moment-matching-weight** and defaults to zero;
$\lambda_v$ is controlled by **--sleep-moment-matching-variance-weight**.
The penalty differentiates through recognition posterior means and variances,
while the generated samples, assignments, and codebook targets are treated
as fixed.

### Mutual-information regularization

An optional term encourages categorical assignments to retain information about observations. The recognition objective becomes

```math
\mathcal{L}_{\mathrm{recognition}}
=
\mathcal{L}_{\mathrm{S}}
+
\lambda_{\mathrm{MM}}\mathcal{L}_{\mathrm{MM}}
-
\beta I_q(X;K),
```

where

```math
I_q(X;K)
=
H(\bar q(K))
-
\mathbb{E}_{x\sim p_{\mathrm{data}}}
\left[H(q_\phi(K\mid x))\right],
```

and

```math
\bar q(k)
=
\mathbb{E}_{x\sim p_{\mathrm{data}}}
\left[q_\phi(k\mid x)\right].
```

The coefficient $\beta\geq 0$ controls the regularization strength. With $\beta=0$, this additional term is disabled. In shared-latent experiments, the supplied conditional logits are given $u$; this is an information reward for the complete context $(X,U)$, not marginal $I_q(X;K)$, which would require integrating over $q_\phi(u\mid x)$.

### Sampled, analytic, and disabled Wake codebook estimators

Three modes are implemented for the Gaussian codebook contribution to the Wake objective:

- **Sampled:** evaluates the Gaussian codebook log density at sampled categorical and continuous latent variables.
- **Analytic:** integrates the Gaussian codebook log density over the recognition posterior, conditional on its categorical responsibilities and component-conditioned Gaussian parameters.
- **Disabled:** omits the Gaussian codebook log density from the Wake objective. The categorical prior and decoder likelihood remain part of the objective.

For a batch of size $B$, define

```math
r_{nk}=q_\phi(k\mid x_n),
\qquad
q_\phi(z\mid x_n,k)
=
\mathcal{N}
\left(
z;m_{nk},\mathrm{diag}(s_{nk}^{2})
\right).
```

The analytic expected codebook log density is

```math
\begin{aligned}
\mathcal{C}_{\mathrm{cb}}
=
\frac{1}{B}
\sum_{n=1}^{B}
\sum_{k=1}^{M}
r_{nk}
\left[
-\frac{1}{2}
\sum_{j=1}^{d}
\left(
\log(2\pi v_{kj})
+
\frac{s_{nkj}^{2}+(m_{nkj}-\mu_{kj})^{2}}{v_{kj}}
\right)
\right].
\end{aligned}
```

The analytic estimator removes sampling variance from the codebook contribution. The categorical-prior and decoder contributions remain sampled, so this is a partially Rao–Blackwellized Wake estimator rather than a fully analytic Wake objective.

With the disabled estimator, the Wake objective instead uses

```math
\begin{aligned}
\mathcal{L}_{\mathrm{W,no\text{-}cb}}
=
-\mathbb{E}_{\substack{x\sim p_{\mathrm{data}}\\
(k,z)\sim q_\phi(k,z\mid x)}}
\left[
\log p_\pi(k)
+
\log p_\theta(x\mid z)
\right].
\end{aligned}
```

**Important distinction:** disabling the Wake codebook contribution does not disable the Gaussian codebook itself. Its update behavior is controlled independently by the codebook update strategy.

- With `online-moments`, the Gaussian codebook continues to update from recognition-posterior sufficient statistics, even when the Wake codebook estimator is disabled.
- With `gradient`, disabling the codebook contribution removes its Gaussian log-density gradient from the Wake objective. Consequently, the Gaussian codebook receives no such gradient-based update.

The estimator is independent of the initialization strategy and the codebook update strategy.

**Objective interpretation.** The implemented Wake loss is based on the sampled complete-data objective or its partially Rao–Blackwellized variant. It is not an exact marginal-likelihood objective and should not be described as an unbiased estimator of the marginal-likelihood gradient.

## Implementation

The default MNIST model has the following architecture:

| Part | Implementation |
|---|---|
| Statistical codebook | $M$ categorical components, each with a $d$-dimensional mean and diagonal variance |
| Categorical prior | Learnable/fixed factorized prior, or autoregressive PixelCNN prior for spatial maps |
| Decoder | MLP with hidden dimensions $(256,512)$ by default; optional convolutional Bernoulli decoder |
| Observation distribution | Factorized Bernoulli |
| Recognition encoder | MLP with hidden dimensions $(512,256)$ by default; optional convolutional image encoder |
| Architecture selection | Recognition encoder and decoder can independently use MLP or convolutional implementations |
| Categorical recognition head | Predicts $q_\phi(k\mid x)$ |
| Conditional Gaussian heads | Predict component-conditioned means and diagonal variances |
| Shared spatial posterior (optional) | Predicts $q_\phi(u\mid x)$ with mean and diagonal variance shaped `[B,H,W,D]`; conditions the categorical and codebook-Gaussian posterior heads |
| Combined model | WakeSleepModel, with separate generative and recognition parameter groups |

For both supported datasets, flattened observation dimension of 784 and images are flattened before being passed to the networks.

### Codebook update strategy

The Gaussian codebook can be updated either by gradient optimization or by online responsibility-weighted moments:

| Mode | Behavior |
|---|---|
| `gradient` | Optimizes the component means and unconstrained variance parameters with the Wake objective, using Adam |
| `online-moments` | Freezes those Gaussian parameters with respect to gradient optimization and updates them directly from recognition-posterior sufficient statistics |

For a mini-batch of size $B_t$, the updater accumulates the responsibility-weighted sufficient-statistic sums

```math
N_{k,t}
=
\delta_t N_{k,t-1}
+
\sum_{n\in\mathcal{B}_t} r_{nk},
```

```math
A_{k,t}
=
\delta_t A_{k,t-1}
+
\sum_{n\in\mathcal{B}_t} r_{nk}m_{nk},
```

```math
C_{k,t}
=
\delta_t C_{k,t-1}
+
\sum_{n\in\mathcal{B}_t}
r_{nk}\left(s_{nk}^{2}+m_{nk}^{2}\right).
```

The codebook parameters are then obtained from

```math
\mu_{k,t}=\frac{A_{k,t}}{N_{k,t}},
\qquad
v_{k,t}
=
\frac{C_{k,t}}{N_{k,t}}-\mu_{k,t}^{2}.
```

The second moment includes both conditional recognition uncertainty and variation between posterior means. The effective component mass is the decayed responsibility sum $N_{k,t}$. Components below the configured minimum effective mass retain their previous Gaussian parameters. Variances are kept above the codebook variance floor.

The decay is specified per reference batch. For a batch of size $B_t$ and reference size $B_{\mathrm{ref}}$, the implementation uses

```math
\delta_t=\delta^{B_t/B_{\mathrm{ref}}}.
```

The reference batch size is the configured training batch size. The sufficient statistics and update counter are saved in resumable checkpoints.

The online update replaces gradient optimization only for the Gaussian codebook means and variances. The decoder and learnable categorical prior remain in the generative optimizer, and the recognition model is still trained in the Sleep phase.

## Reconstruction warm-up

Every experiment starts from the model layers' standard parameter initialization. The former Stage 1/2/3 initialization modes and external checkpoint hand-offs have been removed.

By default, the runner performs five reconstruction warm-up epochs on real training observations before ordinary Wake--Sleep training. For each observation and spatial position, it forms the posterior-mean latent representation

```math
\bar z_\ell(x)
=
\sum_{k=1}^{M}
q_\phi(k_\ell=k\mid x)\,
m_{\phi,\ell k}(x),
\qquad
\bar z(x)=(\bar z_1(x),\ldots,\bar z_L(x)).
```

For shared-latent models, the warm-up uses the mean of $q_\phi(u\mid x)$ as
a deterministic decoder input and adds the analytic KL from that posterior to
the standard-normal shared prior. This initializes the shared posterior branch
without sampling noise during the reconstruction warm-up. The warm-up objective
therefore has the additional term
$\lambda_u D_{KL}(q_\phi(u\mid x)\Vert p_\omega(u))$ when enabled.

The decoder reconstructs the original observation from this expected latent representation. The warm-up objective is

```math
\mathcal L_{\mathrm{warm}}
=
\lambda_{\mathrm{rec}}\,
\mathbb E_x[-\log p_\theta(x\mid\bar z(x))]
+
\lambda_{\mathrm{KL}}\,
\mathbb E_x\mathbb E_{q_\phi(k\mid x)}
\left[
D_{\mathrm{KL}}\!
\left(q_\phi(z\mid x,k)\,\Vert\,p_\eta(z\mid k)\right)
\right]
+
\lambda_{\mathrm{commit}}\,
\mathcal L_{\mathrm{commit}}
-
\beta_{\mathrm{warm}} I_q(X;K).
```

Only the recognition network and observation decoder are optimized during this phase. The statistical Gaussian codebook and categorical prior are held fixed. The warm-up objective is then replaced by the configured Wake--Sleep objectives; the regularizers configured for ordinary recognition training remain active during that phase.

| Warm-up option | Default | Description |
|---|---:|---|
| `--warmup-epochs` | 5 | Number of reconstruction warm-up epochs; zero disables warm-up |
| `--warmup-reconstruction-weight` | 1.0 | Weight of real-data reconstruction NLL |
| `--warmup-conditional-codebook-kl-weight` | 0.05 | Weight of conditional Gaussian codebook KL |
| `--warmup-commitment-mse-weight` | 0.05 | Weight of soft commitment MSE |
| `--warmup-shared-latent-kl-weight` | 0.05 | Weight of KL(q(u|x) || N(0,I)) when shared latents are enabled |
| `--warmup-mutual-information-weight` | Main MI weight | MI reward weight used during warm-up |

Warm-up and Wake--Sleep phases have separate checkpoint and history files under the experiment directory. The warm-up checkpoint includes model and optimizer state, random-number-generator state, and the training DataLoader generator state. Exact epoch-boundary resumption currently requires `--num-workers 0`. Use `--resume` to continue an interrupted warm-up or the subsequent Wake--Sleep training without repeating completed warm-up epochs.

## MNIST experiment

The default experiment settings are:

| Setting | Default |
|---|---:|
| Dataset | MNIST |
| Training observations | 48,000 |
| Validation observations | 12,000 |
| Official test observations | 10,000 |
| Observation dimension $D$ | 784 |
| Latent dimension $d$ | 2 |
| Number of components $M$ | 32 |
| Batch size | 128 |
| Epochs | 10 |
| Learning rate | $10^{-3}$ |
| Random seed | 42 |
| DataLoader workers | 0 |
| Device | CUDA when available; otherwise CPU |

The training and validation subsets are created by splitting the official 60,000-observation MNIST training set. The official 10,000-observation test set is kept separate.

Training images use dynamic Bernoulli binarization: a new binary observation is sampled when an image is accessed. Validation and test images use deterministic, index-specific binarization so that evaluation inputs remain fixed across passes.

The default optimizer is Adam, with separate optimizer instances for the Wake and Sleep parameter groups.


## Reference experiment: stratified Sleep on MNIST

A 50-epoch stratified-Sleep run was completed with the following configuration:

| Setting | Value |
|---|---:|
| Seed | 42 |
| Training batch size | 256 |
| Validation fraction | 0.2 |
| Components $M$ | 64 |
| Latent dimension | 2 (default) |
| Decoder / recognition hidden dimensions | 128 / 128 |
| Learning rate | $10^{-3}$ |
| Categorical prior | Learned |
| Wake codebook estimator | Sampled |
| Codebook update | Online moments |
| Online-moment decay / minimum mass | 0.99 / 1 |
| Online-moment variance epsilon | $10^{-4}$ |
| Mutual-information weight | 1.0 |
| Conditional codebook KL weight | 1.0 |
| Sleep component sampling | Stratified |
| Sleep diagnostic decay / minimum mass | 0.99 / 1 |
| Epochs | 50 |

With $B=256$ and $M=64$, the stratified sampler draws exactly four Sleep samples per component in each full batch. The importance weight for a sample from component $k$ is $M p_\pi(k)$, preserving the prior-weighted Sleep objective despite equal component allocation.

The observed run summary was:

| Metric | Observed value |
|---|---:|
| Best validation Wake loss (epoch 50) | 190.784521 |
| Final reconstruction NLL | 183.810927 |
| Aggregate posterior perplexity | 17.58 |
| Hard component utilization | 18 / 64 |
| Best validation mutual information (epoch 47) | 2.702376 nats |
| Codebook variance (minimum / mean / maximum) | 0.964577 / 2.337450 / 7.171513 |

These values document one run with seed 42; they are not a comparison against standard Sleep sampling and do not establish a performance advantage. The relatively low aggregate perplexity and hard utilization indicate that the recognition aggregate posterior concentrates on a subset of the available components.

The run can be reproduced with the experiment CLI by selecting `--sleep-component-sampling stratified` and the configuration above. For example, the essential strategy flags are:

```powershell
ws-train --seed 42 --batch-size 256 --num-components 64 --decoder-hidden-dims 128 --recognition-hidden-dims 128 --epochs 50 --categorical-prior learned --wake-codebook-estimator sampled --codebook-update online-moments --online-moments-decay 0.99 --online-moments-min-effective-mass 1 --online-moments-variance-epsilon 1e-4 --mutual-information-weight 1.0 --conditional-codebook-kl-weight 1 --sleep-component-sampling stratified --sleep-diagnostics-decay 0.99 --sleep-diagnostics-min-effective-mass 1
```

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

The project dependencies include PyTorch, TorchVision, NumPy, and Matplotlib. The development dependencies add pytest and Ruff.

For GPU training, install a PyTorch build compatible with your NVIDIA driver and CUDA environment. If CUDA is unavailable, the experiment uses the CPU.

The editable installation registers the ws-train command.

## Getting started

The quickest way to try the project is to run a short experiment with the default configuration:

```powershell
ws-train --epochs 10
```

The command prepares the MNIST data, initializes the model, trains and validates it, saves checkpoints and history, and generates diagnostic artifacts.

You can launch the same experiment in three ways:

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

The root-level train.py remains available for compatibility. For new workflows, the installed command or experiment module is recommended.

### Resume an experiment

To continue an existing run, use --resume:

```powershell
ws-train --resume --epochs 20
```

The epoch argument is the **total target number of epochs**, not the number of additional epochs. If the checkpoint contains 10 completed epochs, the command above trains until epoch 20.

The latest checkpoint restores the model, both optimizer states, trainer and random-number-generator states, experiment history, and the training DataLoader generator state. Exact epoch-boundary resumption is supported with the current default num_workers=0 configuration.

### Start a fresh experiment

To start over and replace the active run's checkpoint and history files, use --restart:

```powershell
ws-train --restart --epochs 10
```

Resume and restart are mutually exclusive. Use restart deliberately because it replaces the existing files for that experiment configuration.

### JSON experiment configurations

The CLI accepts a versioned JSON configuration as its native configuration
source. Relative paths in the file are resolved from the directory in which
the command is launched (normally the repository root):

```powershell
python -m statistical_wake_sleep.experiment --config .\\configs\\fashion_mnist_shared_u_pixelcnn_100ep.json
```

The configuration contains `schema_version`, optional display metadata,
`settings`, `options`, and `checkpoint_root`. Architecture and objective
fields are validated against the same dataclasses used by the CLI. When
`--config` is supplied, individual experiment options cannot be combined
with it; `--resume` and `--restart` remain available as lifecycle flags:

```powershell
python -m statistical_wake_sleep.experiment --config .\\configs\\fashion_mnist_shared_u_pixelcnn_100ep.json --resume
```

A resolved run directory is still derived from the validated settings and
training options. Configuration files are intended to be reusable templates;
the checkpoint metadata and history record the resolved experiment settings.

### Local NiceGUI experiment manager

Install the optional GUI dependencies and launch the dashboard from the
repository root:

```powershell
python -m pip install -e ".[gui]"
ws-gui
```

The dashboard binds to `127.0.0.1:8080` by default. It provides JSON
configuration editing and validation, separate start/resume controls, worker
status and logs, experiment history and plot browsing, CSV diagnostics, and
checkpoint-based generation. The GUI starts training and generation in
separate worker processes, persists job state and logs under `.ws_gui/`, and
allows one active worker at a time to avoid competing GPU workloads.

Set `WS_GUI_HOST` and `WS_GUI_PORT` to change the bind address or port.
Set `WS_PROJECT_ROOT` when launching the GUI from outside the repository
root. The GUI is intended for trusted local use and does not include
authentication or remote-user isolation. The standard training install does
not require NiceGUI; the CLI remains usable without the GUI extra.

## Command-line options

Run the following command to see the complete, current list of options:

```powershell
ws-train --help
```

The main options are:

| Option | Default | Description |
|---|---|---|
| --config | — | Load a versioned JSON experiment configuration |
| --epochs | 10 | Total target number of epochs |
| --resume | Off | Resume from the latest completed epoch |
| --restart | Off | Start a fresh run and replace existing checkpoints |
| --dataset | MNIST | Dataset: MNIST, FashionMNIST, or CIFAR10 |
| --data-dir | data | Dataset directory |
| --checkpoint-root | checkpoints | Root directory for experiment outputs |
| --seed | 42 | Random seed |
| --batch-size | 128 | Training batch size |
| --validation-fraction | 0.2 | Fraction of the official training split reserved for validation |
| --num-posterior-samples | 2 | Posterior samples per observation during validation |
| --download / --no-download | Enabled | Allow or prevent downloading the selected dataset |
| --categorical-prior | learned (MNIST/Fashion-MNIST); pixelcnn (CIFAR10) | learned or uniform factorized prior, or pixelcnn for spatial maps |
| --mutual-information-weight | 0.0 | Weight beta of the mutual-information term |
| --conditional-codebook-kl-weight | 0.0 | Weight of the recognition conditional Gaussian codebook KL |
| --commitment-mse-weight | 0.0 | Weight of the recognition soft commitment MSE |
| --shared-latent-kl-weight | 0.0 | Weight of KL(q(u|x) || N(0,I)); requires --shared-latent |
| --warmup-epochs | 5 | Real-data reconstruction warm-up epochs before Wake--Sleep; zero disables it |
| --warmup-reconstruction-weight | 1.0 | Reconstruction weight during warm-up |
| --warmup-conditional-codebook-kl-weight | 0.05 | Conditional Gaussian KL weight during warm-up |
| --warmup-commitment-mse-weight | 0.05 | Soft commitment MSE weight during warm-up |
| --warmup-mutual-information-weight | Main MI weight | Warm-up MI reward coefficient |
| --recognition-architecture | mlp | Recognition encoder architecture: mlp or conv; CIFAR10 defaults to conv |
| --decoder-architecture | mlp | Decoder architecture: mlp or conv; CIFAR10 defaults to conv |
| --codebook-structure | global (MNIST/Fashion-MNIST); spatial (CIFAR10) | global or spatial latent grid; CIFAR10 uses 8x8/64 components, MNIST/Fashion-MNIST uses 7x7/49 |
| --prior-hidden-channels | 32 | Hidden channel count of the PixelCNN prior |
| --num-components | 32 (MNIST/Fashion-MNIST); 64 (CIFAR10) | Number of categorical codebook components |
| --latent-dim | 2 for global models; derived for spatial models | Dimension of each Gaussian codebook representation; for spatial models it must equal the recognition bottleneck and decoder input channels |
| --num-mixtures | 5 | Number of per-pixel logistic mixture components for CIFAR10 |
| --prior-layers | 5 | Number of masked residual convolution layers in the PixelCNN prior |
| --wake-codebook-estimator | sampled | sampled, posterior, analytic (backward-compatible alias), or disabled; independent of the codebook update strategy
| --codebook-update | gradient | gradient descent or posterior-weighted online moments |
| --online-moments-decay | 0.99 | EMA decay per reference batch |
| --online-moments-min-effective-mass | 1.0 | Minimum decayed responsibility mass for updating a component |
| --online-moments-variance-epsilon | 0.0001 | Positive variance margin above the codebook variance floor |
| --sleep-component-sampling | standard | standard prior sampling or stratified component sampling; PixelCNN requires standard sampling |
| --sleep-moment-matching-weight | 0.0 | Outer weight of the aggregate Sleep moment-matching loss (disabled by default) |
| --sleep-moment-matching-variance-weight | 1.0 | Relative weight of variance matching within the aggregate moment loss |
| --sleep-diagnostics-decay | 0.99 | EMA decay per reference batch for Sleep moment diagnostics |
| --sleep-diagnostics-min-effective-mass | 1.0 | Minimum decayed component mass used in moment comparisons |

### Example: posterior-driven gradient descent

```powershell
ws-train --codebook-update gradient --wake-codebook-estimator posterior --epochs 20
```

### Posterior-driven codebook updates

Both codebook update strategies can use the full recognition posterior rather
than a sampled or argmax component assignment. For observation $x_n$ and
assignment position $\ell$, define the categorical responsibility and
conditional Gaussian posterior by

$$
\begin{aligned}
r_{n\ell k}
&= q_\phi(k_\ell=k\mid x_n), \\
q_\phi(z_{n\ell}\mid x_n,k)
&= \mathcal{N}\!\left(
m_{n\ell k},
\operatorname{diag}(v_{n\ell k})
\right).
\end{aligned}
$$

For a global codebook, omit the position index $\ell$ and the corresponding
sum over positions. For a spatial codebook, retain both batch and position
indices and sum over all image-position assignments.

**Posterior-weighted online moments** (`--codebook-update online-moments`)
accumulate the batch sufficient statistics

$$
\begin{aligned}
S_k^{(0)} &= \sum_{n,\ell} r_{n\ell k}, \\
S_k^{(1)} &= \sum_{n,\ell} r_{n\ell k}m_{n\ell k}, \\
S_k^{(2)} &= \sum_{n,\ell}
r_{n\ell k}\left(v_{n\ell k}+m_{n\ell k}^2\right).
\end{aligned}
$$

The configured exponential moving average is applied to these sufficient
statistics. Their normalized first and second moments directly update each
Gaussian component. In the spatial model, the batch and position axes are
pooled because the Gaussian codebook is shared across positions. No
categorical sampling or hard assignment is used for this update.

**Posterior-driven gradient descent** with
`--codebook-update gradient` and `--wake-codebook-estimator posterior` minimizes
the exact expected Gaussian
codebook negative log likelihood

$$
\begin{aligned}
\mathcal{L}_\eta
&= -\frac{1}{B}
   \sum_n\sum_\ell\sum_k
   r_{n\ell k}\,
   \mathbb{E}_{q_\phi(z_{n\ell}\mid x_n,k)}
   \left[
   \log p_\eta(z_{n\ell}\mid k)
   \right].
\end{aligned}
$$

This expectation is analytic for diagonal Gaussians, so gradients flow through
the codebook means and variances without sampling the categorical assignment or
continuous latent for this term. The recognition parameters are treated as
fixed targets during the Wake update. The preferred estimator name is
`posterior`; the existing `analytic` name remains supported as an alias.

To compare the two update methods, keep the data, architecture, seed, objective
weights, and learning rate fixed, and change only `--codebook-update`. Use
`--wake-codebook-estimator posterior` in both runs so the reported Gaussian
codebook term uses the same posterior expectation. In online-moments mode the
codebook is updated by the EMA, not by that Wake gradient; the posterior
estimator still gives a non-sampled codebook-loss diagnostic.

### Example: posterior-driven online codebook moments

```powershell
ws-train --codebook-update online-moments --wake-codebook-estimator posterior --online-moments-decay 0.99 --online-moments-min-effective-mass 1.0 --epochs 20
```

### Example: online codebook moments with disabled Wake estimation

```powershell
ws-train --codebook-update online-moments --wake-codebook-estimator disabled --epochs 20
```

### Example: stratified Sleep sampling

```powershell
ws-train --sleep-component-sampling stratified --epochs 20
```

For `B >= M`, the sampler allocates `floor(B/M)` or `ceil(B/M)` samples to
every component. Each sample from component `k` receives the importance
weight `B * p_pi(k) / n_k`, where `n_k` is its component's allocated sample
count. If `B < M`, a uniformly selected subset of distinct components is
sampled and the Horvitz-Thompson weight `M * p_pi(k)` is used. Both estimators
target the same prior-weighted Sleep objective as ordinary sampling.

### Enabling aggregate Sleep moment matching

The mathematical definition and component-weighting rules are given in the
Sleep-phase section above. The loss is disabled by default. To enable it with
an outer coefficient of 0.1 and equal mean/variance weighting:

```powershell
ws-train --sleep-moment-matching-weight 0.1 --sleep-moment-matching-variance-weight 1.0 --epochs 50
```

The history records the raw mean and variance penalties as well as the actual
generative and recognition optimizer objectives. Console output reports the
configured weights and each weighted contribution, including the negative
mutual-information reward. The detached Sleep moment EMA remains a separate
diagnostic and is not used to compute gradients.

### Convolutional recognition encoder

The recognition network can use either the original MLP encoder (the default)
or a convolutional image encoder:

```powershell
ws-train --recognition-architecture conv --epochs 10
```

The convolutional encoder reshapes the flattened 784-dimensional input
to a single-channel 28x28 image, applies two stride-two convolutional blocks,
and maps the resulting features to the same categorical and component-wise
Gaussian heads used by the MLP. The decoder and statistical codebook remain
unchanged. Existing checkpoints without an explicit architecture field are
interpreted as using the MLP encoder.

### Convolutional Bernoulli decoder

The generative network can use the original MLP decoder (the default) or an
optional convolutional Bernoulli decoder:

```powershell
ws-train --decoder-architecture conv --epochs 10
```

The convolutional decoder projects each latent vector to a
$64\times7\times7$ feature map, upsamples it with transposed convolutions to a
single-channel $28\times28$ image, and returns flattened 784-dimensional
Bernoulli logits. It preserves the flattened likelihood interface and supports
the existing empirical pixel-frequency output-bias initialization. The
convolutional decoder requires flattened observation dimension of 784; the statistical codebook and
Wake–Sleep objectives are unchanged.

### Combined convolutional encoder and decoder

The two architecture choices can also be enabled together:

```powershell
ws-train --recognition-architecture conv --decoder-architecture conv --epochs 20
```

This selects convolutional networks on both sides of the latent-variable
model. The categorical prior, statistical Gaussian codebook, and Wake–Sleep
training objectives remain the same. Both MLP implementations remain the
defaults. The selected architectures are stored in checkpoint metadata and
reconstructed by the checkpoint-generation script; legacy checkpoints without
architecture metadata default to MLP implementations.

### Example: reconstruction warm-up with spatial convolutional models

```powershell
ws-train --dataset CIFAR10 --batch-size 32 --warmup-epochs 5 --warmup-conditional-codebook-kl-weight 0.05 --warmup-commitment-mse-weight 0.05 --latent-dim 128 --epochs 50
```

For spatial convolutional models, `--latent-dim` defaults to the final recognition bottleneck channel width. That is also the input channel count of the generative decoder's latent projection; the projection's output width is independently configured by the first decoder feature width. For example, recognition channels `32 64 128`, decoder feature channels `64 64 32`, and `--latent-dim 128` define a 128-dimensional codebook representation.

The configuration validates incompatible combinations before training starts.

### Shared latent posterior regularization

For a shared spatial field, `--shared-latent-kl-weight` adds
\[
\lambda_u\,\mathbb E_{q_\phi(u\mid x)}
\left[\log q_\phi(u\mid x)-\log p_\omega(u)\right]
\]
to the recognition objective. The KL is summed over all spatial positions
and latent channels for each observation, then averaged over the batch, using
the same scaling as the reconstruction warm-up. It requires
`--shared-latent`; the default weight is zero. It is separate from the
conditional codebook KL and commitment MSE coefficients.

## Native RGB CIFAR-10 (experimental)

The CIFAR-10 pipeline retains the official 32×32 RGB images and their original 8-bit channel values. The default experiment configuration is resolved automatically when selecting `--dataset CIFAR10`:

| Setting | CIFAR-10 default |
|---|---:|
| Image shape | $3\times32\times32$ |
| Observation dimension $D$ | 3,072 |
| Observation model | Discretized mixture of logistics |
| Logistic mixture components per pixel | 5 |
| Latent grid | $8\times8$ |
| Spatial codebook components $M$ | 64 |
| Recognition architecture | Convolutional |
| Decoder architecture | Convolutional |
| Categorical prior | PixelCNN |

The loader maps the original 8-bit RGB values to $[-1,1]$ while preserving all 256 quantization levels. It uses no binarization or random dequantization. The official training split is divided reproducibly into disjoint training and validation subsets; the official test split remains separate.

Run from the repository root:

```powershell
ws-train --dataset CIFAR10 --epochs 100 --batch-size 64 --checkpoint-root .\runs\cifar10_rgb_seed42
```

CIFAR-10 automatically selects the 64-component spatial codebook, convolutional encoder and decoder, discretized-logistic observation model, and PixelCNN prior. The latent dimension defaults to the recognition bottleneck channel count (128 for the default channel schedule) and must match the decoder input channels. These choices can be adjusted where supported; for example, `--categorical-prior learned` selects the factorized learnable prior, `--num-mixtures 7` changes the number of logistic mixture components, and `--latent-dim 96` requires matching recognition and decoder bottleneck widths.

Training checkpoints, history, and RGB diagnostic figures are saved automatically. The RGB artifact set includes validation inputs with posterior-sampled reconstructions, images sampled from the complete prior, PixelCNN-sampled 8×8 component maps paired with generated RGB observations, and 8×8 position-resolved categorical and recognition diagnostics from the training history. RGB display values are converted from the model's $[-1,1]$ range to the image display range; generated observations retain the 256-level quantization.

## Fashion-MNIST PixelCNN comparison

Fashion-MNIST can use the same spatial PixelCNN model as MNIST because both datasets provide single-channel $28\times28$ images. The loader applies dynamic Bernoulli binarization to training observations and deterministic binarization to validation and test observations. Class labels are not used as training targets; they are used only for post-hoc component/class association diagnostics.

From the repository root, run `scripts/run_fashion_mnist_pixelcnn_comparison.ps1`. The script performs a matched 50-epoch comparison between gradient-based codebook updates and online responsibility-weighted moments. Both runs share the seed, split, architectures, PixelCNN capacity, mutual-information weight, and Wake estimator. Separate checkpoint roots are used, and the script refuses to overwrite an existing comparison.

## Spatial statistical codebook

The spatial convolutional recognition pyramid downsamples the 28×28 image
through intermediate scales and terminates at a $7\times7$ latent bottleneck.
Each of its 49 positions has a categorical assignment, while all positions
share the same 49 diagonal-Gaussian codewords. With latent channel dimension
$d$, the latent map has shape $d\times7\times7$. The generative pyramid
starts at that same spatial grid and upsamples through the corresponding
scales to reconstruct the image.

```powershell
ws-train --recognition-architecture conv --decoder-architecture conv --codebook-structure spatial --num-components 49 --latent-dim 128 --epochs 50 --checkpoint-root .\runs\spatial_cnn_cnn_49
```

By default, the spatial generative prior factorizes over positions,
using the same learned or uniform categorical prior at each position.
Wake and Sleep prior/codebook/posterior terms are summed over the 49 sites.
The mutual-information reward is calculated as the sum of marginal
per-position informations. Online codebook moments and diagnostics aggregate
over all image-position assignments. The current spatial mode uses a $7\times7$ latent grid for 28×28 grayscale
images and therefore requires `--num-components 49`, convolutional
recognition and decoder networks, and a flattened observation dimension of
784. The continuous latent dimension is independent of that observation
dimension: it defaults to the final recognition bottleneck channel width
(128 with the default spatial channel schedule), and an explicit
`--latent-dim` must match that width. Both MNIST and Fashion-MNIST satisfy the
image-shape requirement. Existing checkpoints without `codebook_structure`
metadata continue to load as `global`.

The default `learned` and `uniform` categorical priors retain this
factorized formulation. The optional `pixelcnn` prior instead models the
joint component map autoregressively in row-major order:
```math
p_\psi(\mathbf{k})=
\prod_{\ell=1}^{49}p_\psi(k_\ell\mid k_{<\ell}).
```
A masked type-A convolution and masked type-B residual convolutions ensure
that each site's logits depend only on preceding component assignments.
The Gaussian codebook remains shared across positions and is sampled after
the full categorical map has been generated.

For the first PixelCNN implementation, stratified Sleep sampling and the
factorized categorical-prior KL-to-uniform regularizers are rejected because
their current estimators assume independent categorical sites. The validation
prior component marginals are estimated separately at each position from 256
ancestral maps with Jeffreys smoothing. Prior entropy and perplexity are the
mean per-position marginal entropy and perplexity is its exponential,
which is the geometric mean of per-position marginal perplexities. The
categorical-prior NLL is the exact teacher-forced joint negative log
probability averaged per map.

Without a shared latent, the spatial mutual-information reward remains the sum of the
position-wise marginal informations
```math
\sum_{\ell=1}^{49}
\left[H(\bar q_\ell(K))-\mathbb E_x H(q_\ell(K\mid x))\right].
```
With shared latents, the logits are conditional on a sampled $u\sim q_\phi(u\mid x)$, so the reward measures position-wise information in the complete context $(X,U)$ about $K$, not the marginal $I_q(X;K)$ (which would require integrating over $q_\phi(u\mid x)$). In either case, the sum is a local information reward, not the joint map mutual information when assignments are dependent across positions.
Likewise, the reported posterior-prior divergence is the sum of position-wise
marginal KL diagnostics, not the joint divergence between the recognition-map
distribution and the PixelCNN prior.

Example:
```powershell
ws-train --recognition-architecture conv --decoder-architecture conv --codebook-structure spatial --num-components 49 --categorical-prior pixelcnn --prior-hidden-channels 32 --prior-layers 5 --mutual-information-weight 0.5 --epochs 50 --checkpoint-root .\runs\spatial_pixelcnn_mi0p5
```

## Shared spatial latent field

Enable the shared Gaussian field for a spatial model with:

```powershell
ws-train --shared-latent --epochs 50
```

For MNIST and Fashion-MNIST, this option selects the spatial convolutional
recognition and decoder architectures and the PixelCNN categorical prior.
The latent dimension defaults to the recognition bottleneck channel count.
The spatial decoder concatenates z and u at the latent grid, so its initial
projection receives 2D channels while the codebook dimension remains D.

The conditional categorical prior is

$
p_\pi(k_{1:S}|u)=\prod_{s=1}^{S}p_\pi(k_s|k_{<s},u).
$

The PixelCNN retains causal masking on categorical assignments. A separate
unmasked convolutional conditioning network processes the complete u map,
so every categorical prediction can use all shared-latent positions while
remaining autoregressive in k. Density evaluation is parallel with teacher
forcing; ancestral categorical sampling remains sequential.

The default is to condition PixelCNN on u. Disable that pathway for the
unconditional-prior ablation while retaining u in the decoder:

```powershell
ws-train --shared-latent --no-pixelcnn-condition-on-shared-latents --epochs 50
```

Use `--shared-conditioning-layers` to configure the depth of the unmasked
conditioning CNNs in recognition and PixelCNN. These choices, together with
the shared-latent flag, are saved in checkpoint metadata and restored by
interactive generation.

## Checkpoints and outputs
Each experiment writes to a configuration-specific directory under the checkpoint root. A default run uses a directory similar to:

```text
checkpoints/
└── mnist_ws_seed42/
    ├── latest.pt
    ├── best.pt
    ├── best_mutual_information.pt
    ├── best_soft_commitment.pt
    ├── best_reconstruction_nll.pt
    ├── history.json
    ├── plots/
    └── diagnostics/
```

The main files are:

- **latest.pt** — state of the most recently completed epoch, including optimizer states, random-number-generator states, online codebook moment sufficient statistics when selected, and Sleep diagnostic EMA state.
- **best.pt** — checkpoint with the lowest validation Wake loss.
- **best_mutual_information.pt** — checkpoint with the highest validation mutual information.
- **best_soft_commitment.pt** — checkpoint with the lowest validation soft-commitment MSE between recognition posterior means and Gaussian codebook means. For spatial codebooks, the position-wise values are summed.
- **best_reconstruction_nll.pt** — checkpoint with the lowest validation reconstruction NLL, estimated from posterior latent samples.
- **history.json** — experiment configuration, per-epoch training and validation metrics, best values and epochs for each selection criterion, and runtime reporting. Each epoch record includes `runtime_seconds` for training plus validation; `runtime_summary` stores the cumulative and mean measured epoch times. Older checkpoints without timing metadata remain resumable and are marked as untimed.
- **plots/** — generated training, validation, reconstruction, and generation figures.
- **diagnostics/** — component-to-digit association tables.

The console reports the training-plus-validation runtime after each epoch and the cumulative and mean epoch runtimes in the experiment summary. Timing covers the training and validation passes; it excludes checkpoint serialization and diagnostic artifact generation. CUDA work is synchronized at the timing boundaries so the reported wall-clock durations include queued GPU operations.

Before training, the runner prints the instantiated model specification: observation and latent shapes, recognition encoder and heads, categorical prior, Gaussian codebook, observation decoder and likelihood, and the trainable parameter counts for each main model section and the complete model. For spatial convolutional models, this reports the active convolutional layers and position-wise heads rather than unused MLP hidden-dimension settings.

The output directory is created automatically. To keep a smoke test separate from the default run:

```powershell
ws-train --epochs 1 --checkpoint-root .\smoke_test
```

Downloaded data and local checkpoints are intended to remain outside version control.

## Evaluation and diagnostics

Validation computes the Wake loss using the selected codebook estimator:

- **Sampled:** Monte Carlo estimate of the complete-data Wake objective.
- **Analytic:** analytic expectation of the Gaussian codebook contribution, with the remaining contributions estimated using posterior samples.
- **Disabled:** Wake objective without the Gaussian codebook log-density contribution.

The reconstruction negative log likelihood (NLL) is evaluated using posterior latent samples.

Categorical and codebook diagnostics include:

- Mean conditional categorical entropy.
- Aggregate posterior entropy and perplexity.
- Hard component assignments and component utilization.
- Prior entropy and prior perplexity; PixelCNN reports mean position-wise marginal values.
- Joint categorical-prior negative log likelihood (nats per component map).
- Mutual information; for spatial codes, the reported reward is the sum of position-wise marginal informations.
- Sum of position-wise marginal posterior-prior KL diagnostics for spatial codes; this is not a joint map divergence for PixelCNN.
- Minimum, mean, and maximum codebook variances.

Recognition-posterior variance diagnostics provide additional information about the continuous latent representation:

- **Posterior mean RMS:** root-mean-square magnitude of the recognition posterior means.
- **Within-component variance:** average conditional variance within recognition Gaussian components.
- **Between-observation variance:** variation associated with posterior means across observations.
- **Total posterior variance:** combined within-component and between-observation variance.
- **Codebook mean RMS:** root-mean-square magnitude of the Gaussian codebook means.

Per-component variance decomposition values are also stored in the experiment history. These diagnostics help distinguish uncertainty within individual recognition distributions from variation in their means across observations.

Sleep diagnostics are recorded in the same epoch history:

- **Batch component coverage:** fraction of codebook components represented in the generated Sleep batch.
- **Importance-weight ESS fraction:** effective sample size of the stratified importance weights divided by the batch size; it is 1 for standard prior sampling.
- **EMA mean RMSE:** root-mean-square difference between the recognition-recovered component means and the corresponding generator means.
- **EMA log-variance RMSE:** root-mean-square difference between their log variances.
- **EMA recovered within/between variance:** decomposition of recognition-recovered variance into average conditional posterior variance and variation between posterior means.

The Sleep EMA itself is diagnostic-only: its detached statistics do not enter the optimization objective or update the generative codebook. The optional aggregate moment-matching term described above is a separate differentiable recognition loss. The EMA sufficient statistics are stored in resumable checkpoints.

The validation Wake loss is not a marginal log likelihood. The reconstruction NLL is evaluated using posterior latent samples and should not be interpreted as an exact marginal data likelihood.


### Spatial position-resolved diagnostics

For spatial codebooks, validation metrics are recorded separately for every
latent-grid position in row-major order: 49 positions on the 7×7 grayscale
grid, or 64 positions on the 8×8 CIFAR-10 grid. These include hard assignment
counts and utilization, aggregate posterior and prior marginals, aggregate
and conditional posterior entropies, prior entropy, marginal mutual
information, and posterior-to-prior marginal KL.

The evaluation pipeline derives the grid geometry from the saved experiment
metadata. It generates position-specific categorical maps and heatmaps
showing the evolution of position-wise mutual information and
posterior-to-prior KL over training epochs.

The spatial mutual-information and posterior-prior KL metrics reported as
scalar values are sums of their position-wise marginal values. They are
not joint mutual information or joint divergence measures for the complete
categorical map. For PixelCNN priors, prior marginal probabilities are
estimated from ancestral component maps, while the categorical-prior NLL
is the exact teacher-forced joint negative log probability per map.

Spatial recognition diagnostics additionally retain component-conditioned
statistics for every position and component. These include recognition
posterior means and a posterior-mass-weighted variance decomposition into
within-component conditional variance, between-observation variance, and
total posterior variance. These describe the recognition distributions,
not the generative Gaussian codebook parameters.


### Generated figures

The artifact pipeline generates:

- Training and validation loss histories.
- Categorical-prior fit/regularization and codebook diagnostics.
- Component assignment and component-usage plots.
- Validation reconstructions (Bernoulli probabilities for grayscale models; posterior-sampled discretized-logistic RGB observations for CIFAR-10).
- Generations sampled from the complete learned prior, including native RGB samples for CIFAR-10.
- Component-balanced generations for inspecting individual components.
- Two-dimensional recognition component-mean geometry, including the global posterior mean and aggregate posterior component masses.
- Decoder probabilities at component means for Bernoulli models, or
  quantized RGB samples at component means for the discretized-logistic model.
- Two-dimensional Gaussian codebook visualizations when $d=2$.
- Position-resolved spatial categorical diagnostics, including 7×7 grayscale
  maps, 8×8 CIFAR-10 maps, and epoch-by-position heatmaps of marginal
  information and prior mismatch.
- Position-specific posterior-expected recognition mean maps.
- Position- and component-conditioned recognition mean heatmaps for each
  latent dimension.
- Position- and component-conditioned recognition variance heatmaps,
  showing within-component, between-observation, and total posterior variance.
- PixelCNN spatial prior-map generations and component-mean decodings for
  grayscale models, pairing sampled 7×7 assignment maps with images or
  decoder probabilities.
- Native RGB CIFAR-10 PixelCNN prior maps, using the model's 8×8 grid and
  pairing each sampled assignment map with a discretized-logistic RGB draw.

Figures for the best validation-Wake checkpoint are generated separately from figures for the best validation-mutual-information checkpoint where applicable. Component-balanced generations are diagnostic views of individual components; they are not samples from the complete prior distribution.

The two-dimensional Gaussian visualization shows component means and covariance contours. The contours represent the 68.3% probability regions of the corresponding two-dimensional Gaussians.

### Interactive generation from a saved checkpoint

The interactive generation script loads a trained checkpoint without creating
training data loaders or restoring optimizer state. It reconstructs the model
architecture from the saved experiment configuration, including convolutional
network choices, activation functions, initialization settings, spatial
codebook structure, categorical-prior configuration, and (for CIFAR-10) the
discretized-logistic observation model, RGB geometry, and mixture count.

A checkpoint must be selected explicitly so that generation never silently
falls back to an older experiment. Run the script from the repository root:

```powershell
python .\scripts\generate_from_checkpoint.py --checkpoint ".\runs\spatial_component_variance_main_50ep_20261213\mnist_ws_seed42_spatial_codebook_pixelcnn_c8_l2\best.pt"
```

Choose the checkpoint deliberately:

- `best.pt` selects the epoch with the lowest validation Wake loss.
- `best_mutual_information.pt` selects the epoch with the highest validation mutual information.
- `best_soft_commitment.pt` selects the epoch with the lowest validation soft-commitment MSE.
- `best_reconstruction_nll.pt` selects the epoch with the lowest validation reconstruction NLL.
- `latest.pt` selects the last completed epoch.

The script prints the reconstructed model, recognition and decoder
architectures, activations, initialization settings, codebook structure, and
categorical-prior configuration before generating samples.

For PixelCNN checkpoints, the script estimates position-wise categorical
marginals by drawing 1,024 ancestral component maps by default. It reports
the mean and range of position-wise marginal perplexities, followed by pooled
component frequencies averaged over positions. These pooled frequencies are
descriptive summaries; they do not represent a factorized approximation of
the joint PixelCNN map distribution. The number of diagnostic maps can be
changed with `--prior-diagnostic-maps`.

The interactive loop generates an initial grid of 32 samples and prompts for
the number of images in the next round. Enter a positive integer to continue;
press Enter or type `q` to stop. After choosing the next sample count, you can
enter a new latent standard-deviation scale. Press Enter at that prompt to
retain the previous scale. Each round uses a distinct seed and is saved as a
separate PNG under the checkpoint folder's
`interactive_generations/` directory. Existing files are not overwritten;
the script advances to the next unused round number.

For grayscale spatial PixelCNN checkpoints, each round produces a three-part
figure showing sampled 7×7 component-assignment maps, Bernoulli observations,
and decoder probabilities for the same latent maps. For native RGB CIFAR-10
PixelCNN checkpoints, each round pairs sampled 8×8 assignment maps with
quantized discretized-logistic RGB observations. CIFAR-10 checkpoints using a
factorized categorical prior instead produce RGB prior-sample grids. The
latent standard-deviation scale is applied to the Gaussian codebook samples
before decoding.

The latent standard-deviation scale (s) is applied as
`z = mu_k + s * sigma_k * epsilon`, where
`epsilon ~ N(0, I)` and
`sigma_k = sqrt(diag(Sigma_k))`. For spatial maps this operation is applied
independently to the latent vector at each site using the Gaussian component
assigned to that site. A scale of 1.0 uses the trained codebook distribution;
a scale of 0.0 decodes the component means; values between 0 and 1 reduce
latent spread, and values greater than 1 increase it. Values other than 1.0
are controlled sampling variations rather than samples from the checkpoint's
original Gaussian prior.

The initial scale can be selected with `--std-scale`. The device, output
directory, initial sample count, grid columns, seed, and PixelCNN prior
diagnostic sample count are configurable; use
`python .\scripts\generate_from_checkpoint.py --help` for details.
For example, to begin with a broader latent distribution:

```powershell
python .\scripts\generate_from_checkpoint.py --checkpoint ".\runs\spatial_component_variance_main_50ep_20261213\mnist_ws_seed42_spatial_codebook_pixelcnn_c8_l2\best.pt" --std-scale 1.5
```


To regenerate artifacts from an existing checkpoint and history without extending training, resume with the already completed total epoch count. For example, if the run has completed 10 epochs:

```powershell
ws-train --resume --epochs 10
```

## Project structure

The source code is organized by responsibility:

```text
statistical-quantization-wake-sleep/
├── src/statistical_wake_sleep/
│   ├── data/                 # MNIST, Fashion-MNIST, and CIFAR-10 data loaders
│   ├── evaluation/           # Metrics, diagnostics, and visualizations
│   ├── experiment/           # Experiment orchestration and CLI
│   ├── models/               # Codebook, shared latent, generative, and recognition models
│   ├── objectives/           # Wake and Sleep objectives
│   ├── training/
│   │   ├── ...               # Alternating Wake–Sleep trainer
│   │   ├── codebook_moments.py # Online responsibility-weighted Gaussian updates
│   │   └── sleep_diagnostics.py # Generator-to-recognition moment diagnostics
│   ├── checkpointing.py      # Checkpoint serialization and restoration
│   ├── config.py             # Training configuration
│   └── reproducibility.py    # Random seed setup
├── tests/                    # Automated tests
├── scripts/                  # Interactive checkpoint generation utilities
├── results/                  # Selected experiment results
├── checkpoints/              # Local checkpoints (not version-controlled)
├── data/                     # Downloaded datasets (not version-controlled)
├── train.py                  # Backward-compatible entrypoint
├── pyproject.toml
└── README.md
```

The experiment package is split into focused modules:

| Module | Responsibility |
|---|---|
| config.py | Validated experiment settings and options |
| paths.py | Paths for checkpoints, history, plots, and diagnostics |
| factory.py | Construction of data loaders, model, trainer, and experiment metadata |
| state.py | Validation history and best-checkpoint tracking |
| runner.py | Training, validation, checkpointing, and resumption |
| reporting.py | Metric reporting and history serialization |
| artifacts.py | Evaluation plots and component-digit diagnostic tables |
| cli.py | Command-line parsing and experiment execution |
| __main__.py | Enables python -m statistical_wake_sleep.experiment |

The online moment updater lives in `training/codebook_moments.py`. It is independent of the experiment initialization and Wake codebook estimator.

This separation keeps experiment orchestration distinct from the model, objectives, and training implementation. It also makes individual responsibilities easier to test and maintain.

## Tests and code quality

Run the test suite from the repository root:

```powershell
python -m pytest -q
```

Run Ruff over the source, tests, and compatibility entrypoint:

```powershell
ruff check src tests scripts train.py
```

The tests cover probability distributions and sampling, model interfaces, Wake and Sleep objectives, gradient ownership, warm-up behavior and resumption, checkpoint restoration and selection by validation Wake loss, mutual information, soft commitment, and reconstruction NLL, evaluation metrics, artifact generation, and command-line behavior.

## Research scope

This repository is an experimental implementation of a categorical–Gaussian generative model trained with Wake–Sleep learning.

It does not claim that discrete and continuous latent variables, Gaussian-mixture priors, statistical quantization, or Wake–Sleep learning are individually new.

The MNIST and Fashion-MNIST setups provide grayscale diagnostic test beds. Native RGB CIFAR-10 support is experimental: its training pipeline, RGB reconstruction and prior-generation figures, 8×8 PixelCNN maps, and position-resolved categorical and recognition-history diagnostics are implemented. Broader systematic evaluation remains future work. Claims about generative quality, component specialization, or comparative performance require controlled experiments, suitable baselines, and repeated runs.

The goal is to provide a transparent and reproducible foundation for investigating the integration of statistical quantization into Wake–Sleep learning.
