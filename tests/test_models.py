# unit tests for src/models.py and the fitting logic in src/run.py, on synthetic effects that really are low-rank

import numpy as np

from src import metrics, models
from src.run import predict_split
from src.splits import gene_splits


def synthetic(n_perts=60, n_genes=200, k=5, noise=0.05, seed=0):
	# every perturbation's effect is b + G W g_target + noise, i.e. exactly the shape the linear model assumes
	rng = np.random.default_rng(seed)
	G = rng.normal(size=(n_genes, k))
	W = rng.normal(size=(k, k))
	target = rng.choice(n_genes, size=n_perts, replace=False)
	b = rng.normal(scale=0.1, size=n_genes)
	D = b + 0.1 * G[target] @ W.T @ G.T + noise * rng.normal(size=(n_perts, n_genes))
	return D.astype(np.float32), target


def mean_pearson(D, target, split, method, **kwargs):
	P = predict_split(D, target, split, method, **kwargs)
	scores = [metrics.pearson(np.delete(D[i], target[i]), np.delete(p, target[i])) for i, p in zip(split["test"], P)]
	return np.mean(scores)


def test_no_change_and_mean_baselines():
	D, target = synthetic()
	assert (models.predict_no_change(models.fit_no_change(D, target), target[:3]) == 0).all()
	pred = models.predict_mean(models.fit_mean(D, target), target[:3])
	assert np.allclose(pred, D.mean(axis=0), atol=1e-6)


def test_embedding_uses_only_the_given_rows():
	D, target = synthetic()
	b, G = models.gene_embedding(D[:40], k=5)
	assert G.shape == (200, 5) and np.allclose(b, D[:40].mean(axis=0), atol=1e-6)


def test_linear_recovers_low_rank_effects_on_held_out_perturbations():
	D, target = synthetic()
	split = gene_splits(len(target))[0]
	linear = mean_pearson(D, target, split, "linear")
	mean = mean_pearson(D, target, split, "mean")
	assert linear > 0.9 and linear > mean + 0.3


def test_shuffled_targets_lose_the_signal():
	D, target = synthetic()
	split = gene_splits(len(target))[0]
	assert mean_pearson(D, target, split, "linear", shuffle_seed=1) < mean_pearson(D, target, split, "linear") - 0.3


def test_predictions_do_not_depend_on_test_deltas():
	# leakage check: changing the held-out perturbations' deltas must not change their predictions
	D, target = synthetic()
	split = gene_splits(len(target))[0]
	before = predict_split(D, target, split, "linear")
	D2 = D.copy()
	D2[split["test"]] = np.random.default_rng(5).normal(size=(len(split["test"]), D.shape[1]))
	assert np.allclose(before, predict_split(D2, target, split, "linear"))
