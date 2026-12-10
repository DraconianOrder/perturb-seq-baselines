# Predicting the effects of unseen CRISPRa perturbations with linear and neural models
## Summary
This project evaluates a low-rank linear model and a small neural network (MLP) in predicting gene expression changes following unseen single-gene perturbations, using the [Norman et al. (2019)](https://doi.org/10.1126/science.aax4438) Perturb-seq dataset. Neither model improves on a baseline which predicts the mean effect of the training perturbations. For the MLP, the paired difference in Pearson r relative to the mean baseline is +0.002 [−0.002, +0.006]. The linear model shows no improvement in correlation (−0.017 [−0.039, +0.003]) and has a higher MSE (+2.8e-4 [+6e-6, +7.5e-4]). For both models, using the correct rather than shuffled target genes does not improve prediction. The poorest predictions are for perturbations whose effects are opposite to the response common to most perturbations.

These results are consistent with those of [Ahlmann-Eltze, Huber and Anders (2025)](https://doi.org/10.1038/s41592-025-02772-6), who found that even larger deep-learning models did not outperform simple baselines.

![Per-perturbation error against effect size](results/figure_error_vs_effect_provided.png)

**a**) Mean squared error (the dashed line denotes the error of predicting no change). **b**) Pearson correlation between predicted and true expression changes. **c**) Improvement over the mean baseline for each model and perturbation (positive values indicate an improvement). Each point represents a held-out perturbation. The target gene is excluded from all metrics.

## Question

Given a gene which was not perturbed in the training data, can the effect of activating that gene on the expression of other genes be predicted more accurately than with a baseline which does not account for the identity of the target gene?

## Data

The dataset used is from Norman et al. (2019) -  CRISPR activation (CRISPRa) in K562 cells, with gene expression measured by single-cell RNA-seq, loaded using `pertpy.data.norman_2019()` (111,255 cells × 19,018 genes). This project uses the 105 single-gene perturbations (113 to 1,954 cells per perturbation) and 11,835 control cells, but not the 131 double perturbations.

## Method

1. **Preprocessing.** Raw counts are normalised to 10,000 per cell and log1p-transformed. The resulting matrix matches the processed matrix provided in the dataset to float32 precision (maximum absolute difference of 3.6e-7), which serves as a unit test (in `tests/test_data.py`).
2. **Pseudobulk deltas.** The delta for each perturbation is defined as its mean expression vector minus that of the control cells (calculated using a single sparse matrix product). Thus, no change in expression corresponds to a zero vector.
3. **Sanity check on the perturbations.** In 23 of the 105 perturbations, the target gene shows the largest change in expression, and in 87 it is among the 100 genes with the largest changes. Only two target genes do not show an increase in expression (CKS1B and CELF2), both of which are already among the most highly expressed genes in the control cells.
4. **Gene selection.** The 5,000 highly variable genes provided in the dataset are used, along with all target genes (5,035 genes in total). All analyses are repeated with 5,052 genes selected using only control cells, i.e. without using any perturbation information. The conclusions are unchanged.
5. **Splits.** 5-fold cross-validation is performed at the level of perturbations rather than individual cells (67 training, 17 validation and 21 test perturbations per fold). This means that each perturbation is predicted exactly once, without any of its cells having been used in training.
6. **Models.** Each held-out perturbation is described only by its target gene.
   - **No change**: predict zero.
   - **Mean baseline**: predict the mean delta of the training perturbations.
   - **Low-rank linear**: delta = b + G W g, where G (genes × 10) is a PCA embedding of the genes calculated from the training deltas, g is the row of G corresponding to the target gene, and W (10 × 10) is fitted using ridge regression (penalty 0.1).
   - **MLP**: W in the linear model is replaced by a network with two hidden layers of 64 ReLU units each. The output layer is initialised to zero, such that the initial predictions are those of the mean baseline. The network is trained using AdamW with weight decay and early stopping based on the validation perturbations, then refitted using both the training and validation sets. Predictions are averaged over 5 seeds.
7. **Metrics.** For each held-out perturbation, three metrics are calculated: mean squared error, Pearson correlation across all genes, and Pearson correlation across the 20 genes with the largest changes in expression. The target gene is excluded from all three metrics, as its increase in expression is relatively easy to predict and would inflate the scores. 95% confidence intervals are calculated by bootstrapping over perturbations. Methods are compared by bootstrapping the paired differences in scores for each perturbation.

## Results

Paired differences from the mean baseline, calculated for 105 held-out perturbations using the set of 5,035 genes. A positive difference in Pearson r or a negative difference in MSE indicates an improvement over the baseline.

| Method | Pearson r | Pearson r, top 20 genes | MSE |
|---|---|---|---|
| Low-rank linear | −0.017 [−0.039, +0.003] | −0.011 [−0.053, +0.026] | +2.81e-04 [+6.1e-06, +7.5e-04] |
| MLP | +0.002 [−0.002, +0.006] | +0.004 [−0.002, +0.011] | −8.5e-06 [−2.4e-05, +4.9e-06] |
| Linear, shuffled targets | −0.014 [−0.034, +0.002] | −0.018 [−0.044, +0.006] | +5.8e-05 [−4.8e-05, +1.7e-04] |
| MLP, shuffled targets | +0.001 [−0.001, +0.003] | +0.002 [−0.004, +0.007] | −5.4e-06 [−1.5e-05, +3.9e-06] |

Using the gene set derived from the control cells gives similar results (linear −0.018 [−0.040, +0.002], MLP +0.001 [−0.004, +0.006]). Absolute scores for all methods using both gene sets are provided in [`results/results_table.md`](results/results_table.md), which is generated by `src/report.py`.

**Performance of the mean baseline.** Most perturbations result in a common pattern of changes in gene expression. This explains why the mean baseline gives a relatively high correlation (mean Pearson r ≈ 0.5). To improve on this baseline, a model must predict the component of the response specific to a perturbation, using only the target gene.

**Performance of the MLP relative to the mean baseline.** The best epoch was typically between 0 and 30 out of a maximum of 3,000. Due to early stopping, the MLP therefore remained close to its initial predictions (the mean baseline). This suggests that little of what it learnt from the target-gene input generalised to unseen perturbations. The linear model, on the other hand, does not use early stopping and applies the full fitted adjustment, including noise.

## Extra: checking if doubles are additive
The dataset contained 131 double perturbations, all of which had both singles also within the dataset. To explore how each pair of genes might interact with each other, we can compare the observed effect of each double to the sum of the effects of the constituent singles. The observed effect of the double `A+B` is found by `change(A+B) = mean(A+B cells) - mean(control cells)`. The additive prediction is found by `change(A) + change(B)`.

![Double perturbations versus additive prediction](results/doubles_additive.png)

| per double | median | range |
|---|---|---|
| Pearson(observed, additive) | 0.917 | 0.365 to 0.977 |
| slope c in observed ≈ c × additive | 0.851 | 0.340 to 1.547 |

- **Additivity explains most of the shape** of a double's response (median Pearson 0.92), but **most doubles have a weaker repsonse** than the additive prediction (74% have slope < 1)
- The **strongest predicted doubles** are the furthest below y = x. Since noise affects weak doubles more (and tends to shift points below the line), this suggests this could be due to a saturating response rather than purely noise.
- The doubles **above y = x** match the neomorphic (CBFA2T3+FEV) and CBL-module synergistic interactions (CNN1+UBASH3A, CBL+UBASH3A, PTPN12+UBASH3A) reported by [Norman et al. (2019)](https://doi.org/10.1126/science.aax4438).

Results for each double are in `results/doubles_additive.csv`.

## Failure analysis

- **Perturbation effect size.** Pearson r increases with effect size (Spearman ρ ≈ +0.44, p < 1e-5). For the mean baseline, the mean correlation is 0.38 for the weaker half of perturbations and 0.60 for the stronger half. This is likely due to the greater contribution of noise to weaker perturbation effects.
- **Perturbations with effects opposite to the common response.** Across all methods, the perturbations with the poorest predictions have a negative correlation with the mean baseline: MAP2K3 (r −0.56), MAP2K6 (−0.52), CSRNP1, MAML2, SLC38A2, ZC3HAV1 and BAK1. However, all show a substantial increase in target gene expression (z = 9 to 43 standard errors), indicating that the guides were effective. Rather, their effects oppose the common response, which the models were unable to predict using the target-gene embedding. MAP2K3 and MAP2K6 are related kinases which both activate the p38 MAPK pathway.
- **CKS1B.** The linear model performs worst relative to the mean baseline on this perturbation (r of 0.003 compared with 0.616 for the baseline). One possible explanation is that the high expression of CKS1B gives it an extreme row in the gene embedding, resulting in a large and inaccurate adjustment to the mean prediction. This was not tested.
- **CELF2.** Despite the lack of an increase in target gene expression, prediction accuracy is similar to that of an average perturbation. This is consistent with the effect being largely comprised of the common response.

## Sanity checks

- Using the true expression changes as the predictions gives an MSE of 0 and a Pearson r of 1.
- Shuffling the correspondence between target genes and training perturbations results in a similar performance to the mean baseline for both models, as expected in the absence of target-specific information.
- Modifying the true deltas of the held-out perturbations has no effect on their predictions (a test for data leakage, provided in `tests/`).
- With synthetic data containing low-rank structure, both models substantially outperform the mean baseline. This demonstrates that the pipeline can detect such a signal when present.

## Limitations

- The analysis is limited to one dataset, one cell line (K562), one type of perturbation (CRISPRa), and 105 perturbations. Each model is trained on only 84 perturbations.
- The Norman 2019 Perturb-seq dataset targets genes involved in cell cycle and growth, so systematic differences between control and perturbed cells due to phase-composition differences are expected (see Viñas Torné *et al.* 2026). This project did not separate phase-composition shifts from within-phase expression changes.
- A perturbation is described only by the response pattern of its target gene in the same dataset. No prior knowledge (pathways, interaction networks, or gene embeddings derived from other datasets) is incorporated. Such information may be necessary to predict perturbations with effects opposite to the common response.
- Hyperparameters are fixed rather than optimised (10 PCA components, ridge penalty of 0.1, MLP size and learning rate). Optimising the ridge penalty using the validation set would serve a similar purpose to early stopping in the MLP and would likely result in predictions closer to those of the mean baseline.
- The highly variable genes provided in the dataset were selected using all cells, including those of the held-out perturbations. However, selecting genes based on the control cells alone accounts for this and leads to the same conclusions.
- Effects are calculated from the mean expression across cells (pseudobulk), so heterogeneity within perturbation groups is not accounted for. The 20 genes with the largest true changes in expression are used as an approximation to a differential expression test.
- Confidence intervals account for resampling of perturbations but not for variation in the cross-validation partition, which is generated using a single fixed seed.
- Doubles analysis has no confidence intervals, and the slope is biased slightly below 1 due to the extra noise from summing two singles.
- No model is trained to predict held-out doubles.

## Reproducing the results

[uv](https://docs.astral.sh/uv/) is required. The exact versions of all packages are specified in `uv.lock`.

```bash
git clone <this repository> && cd <repository>
uv sync --locked
uv run bash reproduce.sh
```

`uv sync --locked` installs the package versions specified in `uv.lock` (and stops if the lock file is out of date). `reproduce.sh` runs the unit tests followed by the full pipeline on the real dataset (downloaded on the first run). All tables and figures are saved in `results/`.

## Repository layout

```
src/data.py       loading, preprocessing, pseudobulk deltas, target-gene checks, gene selection
src/splits.py     5-fold cross-validation over perturbations
src/models.py     the simple baselines (no change, mean, low-rank linear), PCA gene embedding
src/mlp.py        the MLP
src/metrics.py    per-perturbation metrics, bootstrap confidence intervals, paired comparisons
src/run.py        fits every model on every fold, runs the sanity checks, saves results
src/analysis.py   per-perturbation table, failure analysis, figure
src/report.py     writes results/results_table.md
src/doubles.py    tests if doubles are additive, writes results/doubles_additive.csv
reproduce.sh      runs everything, in order, with one command
pyproject.toml    dependencies and pytest settings
tests/            unit tests (pytest, synthetic data) and checks on the real data (scripts)
results/          tables, per-perturbation CSVs, split files and figures
```

## References

- Norman, T. M. *et al*. Exploring genetic interaction manifolds constructed from rich single-cell phenotypes. *Science* **365**, 786–793 (2019). https://doi.org/10.1126/science.aax4438
- Ahlmann-Eltze, C., Huber, W. & Anders, S. Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines. *Nat Methods* **22**, 1657–1661 (2025). https://doi.org/10.1038/s41592-025-02772-6
- Viñas Torné, R., Wiatrak, M., Piran, Z. *et al.* Systema: a framework for evaluating genetic perturbation response prediction beyond systematic variation. *Nat Biotechnol* **44**, 1050–1059 (2026). https://doi.org/10.1038/s41587-025-02777-8
