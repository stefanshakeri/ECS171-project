## Preprocessing and Feature Decisions

Every method gets exactly the same preprocessing, so any difference in results comes from the hyper-parameter optimizer alone.

- **Input representation.** Each 28×28 grayscale image is flattened into a 784-dimensional vector, and pixel values are scaled from [0, 255] to [0, 1]. A one-hidden-layer MLP cannot use spatial structure, so flattening loses nothing it could use. We do not standardize the inputs (subtract the mean, divide by the standard deviation). This follows Bergstra & Bengio's (2012) setup and keeps the search space comparable to theirs.
- **Data splits.**
  - Each dataset's official 60k training images are shuffled with a fixed seed and divided into 50k for training and 10k for validation.
  - The optimizers see only validation accuracy.
  - The official 10k test set is used once per run, to score the best configuration that run found.
  - Class proportions are 8.9–11.4% in every split, so no rebalancing or stratification is needed.
- **No feature selection.** We keep all 784 pixels, even though our EDA found redundancy:
  - Background pixels make up 81% of MNIST and 50% of Fashion-MNIST.
  - MNIST has 68 pixels with zero variance across the training set.
  - 95% of the variance is captured by 153 principal components on MNIST and 186 on Fashion-MNIST.

  Constant inputs are harmless to an MLP, since their weights receive no useful gradient. More importantly, this project tunes the hyper-parameters of a fixed model. Reducing the inputs with PCA or pixel selection would change the model and add another tuning choice that the optimizers would not control.
- **No feature engineering or data augmentation**, for the same reason: the input stays fixed so that only the five searched hyper-parameters vary.
- **Training subsample for compute.** A trial with batch size 20 takes about 17–24 s per epoch on the full 50k training images. For the full experiment we therefore plan to train on the first 10k images of the shuffled training split, with the same subsample for every method and seed. Validation and test sets stay at full size.
