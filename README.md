# Statistical Quantization with Wake-Sleep Learning

A PyTorch research implementation investigating the integration of a
statistical Gaussian-mixture codebook into Wake-Sleep learning.

## Probabilistic model

The generative model is

\[
p_{\theta,\eta,\pi}(x,z,k)
=
p_\pi(k)\,p_\eta(z\mid k)\,p_\theta(x\mid z),
\]

where:

- \(k \in \{1,\ldots,M\}\) is a categorical component index.
- \(z \in \mathbb{R}^d\) is a continuous latent variable.
- \(p_\pi(k)\) is a categorical prior.
- \(p_\eta(z\mid k)\) is a component-specific Gaussian with diagonal covariance.
- \(p_\theta(x\mid z)\) is the observation model.

The recognition model factorizes as

\[
q_\phi(k,z\mid x)
=
q_\phi(k\mid x)\,q_\phi(z\mid x,k).
\]

## Learning procedure

The implementation separates the two learning phases:

**Wake phase:** Infer latent samples from real observations and update
the generative parameters \((\theta,\eta,\pi)\).

**Sleep phase:** Generate synthetic observations and update the
recognition parameters \(\phi\) using the generated latent variables
as targets.

## Initial experimental scope

- Dataset: MNIST
- Observation model: Bernoulli decoder
- Continuous latent dimension: \(d=2\)
- Statistical codebook: learnable diagonal Gaussian components
- Baseline: Wake-Sleep training
- Evaluation: reconstruction, component utilization, codebook statistics,
  generated samples, and likelihood estimates

The experimental configuration and model details will be documented as
the implementation develops.

## Generative visualizations

The training script saves observation-space and latent-space diagnostics for
the checkpoint with the best validation Wake loss:

- **Reconstructions:** validation inputs alongside decoder probabilities
  obtained from posterior samples.
- **Prior generations:** Bernoulli observations sampled from the complete
  learned generative model.
- **Prior generation comparison:** each Bernoulli draw is paired with the
  decoder probabilities for the exact same latent sample. This separates
  conditional image structure from pixel-wise sampling noise.
- **Component-conditioned generations:** balanced Bernoulli draws from each
  Gaussian component. These deliberately bypass the categorical prior.
- **Component probability generations:** balanced Gaussian latent samples
  decoded as probabilities, again bypassing the categorical prior and
  avoiding Bernoulli pixel noise.
- **Component-mean decodings:** decoder probabilities at each Gaussian mean
  \(z=\\mu_k\). These are deterministic component-centre diagnostics.
- **Codebook Gaussian map:** two-dimensional component means, diagonal
  covariance ellipses, and categorical prior probabilities.

The codebook ellipses show the 68.3% probability contour of each
two-dimensional Gaussian, and are not coordinate-wise one-standard-deviation
intervals. The component-balanced figures are diagnostic views of individual
components, not samples from the full prior distribution.

All figures are written to the experiment's `plots/` directory. They can be
regenerated without retraining by resuming an experiment whose requested epoch
target has already been reached, for example:

```powershell
python .\\train.py --resume --epochs 10
```

## Development

The project uses a `src/` layout. Tests are located in `tests/`.
