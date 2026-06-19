# MNIST Transfer Learning & Layer Freezing Analysis

An empirical study evaluating the performance, training speed, and convergence behavior of a 4-layer Fully Connected Network (784 -> 256 -> 128 -> 10) under different training paradigms using PyTorch.

## Core Experiments

### 1. Baseline Fully Connected Network
* Evaluated hyperparameter sensitivity including hidden layer sizes and variable learning rates.
* Trained using cross-entropy loss to establish a rigorous accuracy benchmark on flattened image vectors.

### 2. Feature Extraction & Layer Freezing
* Implemented transfer learning strategies by modifying the classification output layer for downstream tasks.
* Froze early feature extraction layers by disabling gradient updates (`requires_grad = False`) to analyze final-layer adaptation limits.

### 3. Full Network Fine-Tuning
* Unfroze the entire architecture post-partial convergence to optimize downstream classification accuracy and evaluate overall structural stability.

## Key Takeaways
* **Training Efficiency:** Freezing early layers significantly reduced per-epoch backpropagation time while maintaining high target accuracy.
* **Convergence Dynamics:** Pre-training final layers before a full-network unfreeze yielded faster convergence rates than training a randomized network from scratch.
