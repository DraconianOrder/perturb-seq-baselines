## Results

### Provided gene set (105 held-out perturbations)

Mean over held-out perturbations [95% bootstrap CI], target gene excluded:

| Method | Pearson r | Pearson r, top 20 genes | MSE |
|---|---|---|---|
| No change | n/a | n/a | 2.48e-03 [2.00e-03, 3.03e-03] |
| Mean baseline | 0.491 [0.427, 0.549] | 0.506 [0.421, 0.588] | 1.90e-03 [1.54e-03, 2.31e-03] |
| Low-rank linear | 0.473 [0.410, 0.532] | 0.495 [0.406, 0.575] | 2.18e-03 [1.71e-03, 2.76e-03] |
| MLP | 0.492 [0.429, 0.549] | 0.510 [0.422, 0.593] | 1.89e-03 [1.54e-03, 2.30e-03] |
| Linear, shuffled targets | 0.476 [0.410, 0.537] | 0.488 [0.394, 0.572] | 1.95e-03 [1.60e-03, 2.37e-03] |
| MLP, shuffled targets | 0.491 [0.428, 0.549] | 0.508 [0.422, 0.589] | 1.89e-03 [1.53e-03, 2.31e-03] |

Paired difference from the mean baseline [95% bootstrap CI] (positive Pearson / negative MSE = better than the mean):

| Method | Pearson r | Pearson r, top 20 genes | MSE | Better / tied (Pearson r) |
|---|---|---|---|---|
| Low-rank linear | -0.017 [-0.039, 0.003] | -0.011 [-0.053, 0.026] | 2.81e-04 [6.06e-06, 7.48e-04] | 43% / 0% |
| MLP | 0.002 [-0.002, 0.006] | 0.004 [-0.002, 0.011] | -8.46e-06 [-2.39e-05, 4.91e-06] | 26% / 40% |
| Linear, shuffled targets | -0.014 [-0.034, 0.002] | -0.018 [-0.044, 0.006] | 5.83e-05 [-4.84e-05, 1.71e-04] | 43% / 0% |
| MLP, shuffled targets | 0.001 [-0.001, 0.003] | 0.002 [-0.004, 0.007] | -5.42e-06 [-1.52e-05, 3.87e-06] | 48% / 0% |

### Controls gene set (105 held-out perturbations)

Mean over held-out perturbations [95% bootstrap CI], target gene excluded:

| Method | Pearson r | Pearson r, top 20 genes | MSE |
|---|---|---|---|
| No change | n/a | n/a | 2.36e-03 [1.92e-03, 2.85e-03] |
| Mean baseline | 0.502 [0.437, 0.561] | 0.502 [0.415, 0.584] | 1.77e-03 [1.46e-03, 2.14e-03] |
| Low-rank linear | 0.484 [0.418, 0.544] | 0.500 [0.411, 0.578] | 2.04e-03 [1.63e-03, 2.55e-03] |
| MLP | 0.503 [0.438, 0.561] | 0.508 [0.419, 0.591] | 1.78e-03 [1.47e-03, 2.14e-03] |
| Linear, shuffled targets | 0.487 [0.419, 0.548] | 0.486 [0.390, 0.571] | 1.83e-03 [1.52e-03, 2.20e-03] |
| MLP, shuffled targets | 0.502 [0.437, 0.560] | 0.502 [0.414, 0.583] | 1.77e-03 [1.46e-03, 2.14e-03] |

Paired difference from the mean baseline [95% bootstrap CI] (positive Pearson / negative MSE = better than the mean):

| Method | Pearson r | Pearson r, top 20 genes | MSE | Better / tied (Pearson r) |
|---|---|---|---|---|
| Low-rank linear | -0.018 [-0.040, 0.002] | -0.002 [-0.046, 0.036] | 2.66e-04 [1.78e-05, 6.88e-04] | 43% / 0% |
| MLP | 0.001 [-0.004, 0.006] | 0.006 [-0.005, 0.019] | 4.58e-06 [-1.59e-05, 3.12e-05] | 35% / 40% |
| Linear, shuffled targets | -0.015 [-0.034, 0.001] | -0.016 [-0.041, 0.011] | 5.72e-05 [-3.70e-05, 1.54e-04] | 49% / 0% |
| MLP, shuffled targets | 0.000 [-0.002, 0.002] | 0.000 [-0.005, 0.006] | 2.86e-07 [-9.11e-06, 1.07e-05] | 44% / 0% |
