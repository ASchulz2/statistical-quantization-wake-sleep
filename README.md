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

## Development

The project uses a `src/` layout. Tests are located in `tests/`.
