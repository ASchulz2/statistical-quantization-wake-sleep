# Fashion-MNIST PixelCNN experiment (seed 42)

## Scope

This record summarizes two 50-epoch runs of the spatial statistical-quantization Wake–Sleep model on Fashion-MNIST. The runs use the same configuration and differ only in the Gaussian codebook update strategy.

Fashion-MNIST images are single-channel 28 x 28 grayscale observations. Training used dynamic Bernoulli binarization; validation inputs used fixed deterministic binarization. The official training split was divided into 48,000 training and 12,000 validation images. The official test split was not evaluated in these runs.

## Shared configuration

| Setting | Value |
|---|---:|
| Dataset | Fashion-MNIST |
| Seed | 42 |
| Epochs | 50 |
| Batch size | 128 |
| Validation fraction | 0.2 |
| Observation dimension | 784 |
| Spatial latent grid | 7 x 7 (49 positions) |
| Codebook components | 49 |
| Continuous latent dimension | 2 |
| Recognition architecture | Convolutional |
| Decoder architecture | Convolutional |
| Recognition activation | tanh |
| Decoder activation | tanh |
| Categorical prior | Autoregressive PixelCNN |
| PixelCNN hidden channels | 16 |
| PixelCNN masked residual layers | 5 |
| Mutual-information weight | 0.5 |
| Wake codebook estimator | Analytic (posterior expectation) |
| Sleep sampling | Standard |
| Learning rate | 0.001 (default) |

The two runs differ only in the codebook update:
- **Gradient:** codebook Gaussian parameters are updated by gradient descent.
- **Online moments:** codebook Gaussian parameters are updated from responsibility-weighted posterior moments with EMA decay 0.99, minimum effective mass 1.0, and variance epsilon 0.0001.

## Results

| Validation / diagnostic metric | Gradient | Online moments |
|---|---:|---:|
| Best validation Wake loss | 393.523509 (epoch 41) | **391.521148 (epoch 37)** |
| Final validation Wake loss | 398.409556 | **393.217578** |
| Best reconstruction NLL (nats/image) | 209.675567 (epoch 50) | **209.591729 (epoch 50)** |
| Final reconstruction NLL (nats/image) | 209.675567 | **209.591729** |
| Final PixelCNN prior NLL (nats/map) | **52.745315** | 58.152917 |
| Final aggregate posterior perplexity | 7.75 | **9.68** |
| Final hard component utilization | 11 / 49 | **15 / 49** |
| Best sum of position-wise MI (nats) | 77.620519 (epoch 50) | **84.401915 (epoch 50)** |
| Best sum position-wise soft commitment MSE / dim | **0.696376 (epoch 50)** | 1.317848 (epoch 38) |
| Final sum position-wise soft commitment MSE / dim | **0.696376** | 1.524899 |
| Codebook variance min / mean / max | 0.279902 / 2.125079 / 4.376805 | 0.122204 / 2.469612 / 6.096433 |

Bold values only identify the numerically smaller or larger value in a row where the direction is naturally interpretable as a metric comparison; they are not a claim that one method is uniformly preferable. In particular, greater posterior perplexity and hard utilization indicate broader component use, while lower commitment error and lower prior NLL indicate different properties.

## Interpretation

The online-moments run achieved a slightly lower best validation Wake loss (391.52 versus 393.52) and a slightly lower reconstruction NLL (209.59 versus 209.68 nats per image). It also had a higher aggregate posterior perplexity (9.68 versus 7.75), used 15 rather than 11 of the 49 components under hard assignments, and obtained a higher sum of position-wise mutual information (84.40 versus 77.62 nats).

The gradient run, however, had lower soft commitment error (0.696 versus 1.318 at the best commitment checkpoints) and a lower final PixelCNN prior NLL (52.75 versus 58.15 nats per map). The results therefore show a trade-off: online moments coincided with somewhat broader component utilization and marginally lower reconstruction NLL, whereas gradient updates yielded lower commitment error and a better fitted categorical prior under the reported prior-NLL diagnostic.

The reconstruction NLL is the conditional Bernoulli decoder negative log likelihood evaluated using posterior latent samples; it is not an exact marginal data log likelihood. The PixelCNN prior NLL is the joint categorical-map negative log likelihood. Aggregate posterior perplexity and the mutual-information diagnostic are position-wise marginal summaries: the reported spatial mutual information is the sum of the 49 position-wise marginal information values, not the joint map mutual information when positions are dependent.

The hard utilization counts are aggregated over the 49 latent positions. The class-association diagnostics process 588,000 image-position assignments (12,000 validation images times 49 positions); these labels are used only for post-hoc diagnostics and not for training.

## Limitations

This is one matched run per update strategy with seed 42. There are no repeated-seed estimates, confidence intervals, or hypothesis tests. The official Fashion-MNIST test set was not evaluated. The results do not establish a general performance advantage for either update strategy. Additional seeds and a dedicated held-out evaluation would be needed for stronger conclusions.

## Persistent run locations

The checkpoints, histories, plots, and class-association CSVs remain in the local experiment output directories and are intentionally not committed here:

- Gradient:
  `runs/fashion_mnist_pixelcnn_comparison_seed42/gradient/`
- Online moments:
  `runs/fashion_mnist_pixelcnn_comparison_seed42/online_moments/`

Each run directory contains `latest.pt`, criterion-specific best checkpoints, `history.json`, plots, and diagnostics. See the experiment console summaries for exact configuration-specific checkpoint directory names.
