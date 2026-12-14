# PixelCNN codebook update comparison

MNIST, seed 42, 50 epochs.

Shared configuration:
- Batch size: 128
- Validation fraction: 0.2
- Validation posterior samples: 8
- Spatial codebook: 49 positions, latent dimension 2
- PixelCNN prior: 32 hidden channels, 5 residual layers
- Convolutional recognition encoder and decoder
- LeakyReLU, negative slope 0.01
- Mutual-information weight: 0.5
- Wake codebook estimator: posterior
- Initialization: random (default)
- Sleep component sampling: standard (default)
- Learning rate: 1e-3

The only experimental difference is the Gaussian codebook
update strategy: gradient versus online-moments.

Online-moments defaults:
- Decay: 0.99
- Minimum effective mass: 1.0
- Variance epsilon: 1e-4
