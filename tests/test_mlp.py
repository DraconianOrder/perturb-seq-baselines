# unit tests for src/mlp.py, on the same synthetic low-rank effects as tests/test_models.py

import numpy as np

from src import metrics, mlp
from src.run import predict_split
from src.splits import gene_splits
from tests.test_models import synthetic


FAST = {"max_epochs": 400, "seeds": (0, 1)}


def fit(D, target, split, shuffle_seed=None):
	t = target.copy()
	if shuffle_seed is not None:
		fit_idx = np.concatenate([split["train"], split["val"]])
		t[fit_idx] = np.random.default_rng(shuffle_seed).permutation(t[fit_idx])
	model = mlp.fit_mlp(D[split["train"]], t[split["train"]], D[split["val"]], t[split["val"]], **FAST)
	return model, mlp.predict_mlp(model, target[split["test"]])


def mean_pearson(D, target, split, P):
	return np.mean([metrics.pearson(np.delete(D[i], target[i]), np.delete(p, target[i])) for i, p in zip(split["test"], P)])


def test_untrained_mlp_is_the_mean_baseline():
	# zero-initialised last layer: with 0 epochs the prediction is exactly the mean of the fitting deltas
	D, target = synthetic()
	split = gene_splits(len(target))[0]
	model = mlp.fit_mlp(D[split["train"]], target[split["train"]], D[split["val"]], target[split["val"]], max_epochs=0, seeds=(0,))
	fit_mean = D[np.concatenate([split["train"], split["val"]])].mean(axis=0)
	assert model["best_epochs"] == [0]
	assert np.allclose(mlp.predict_mlp(model, target[split["test"]]), fit_mean, atol=1e-5)


def test_mlp_learns_real_signal():
	D, target = synthetic()
	split = gene_splits(len(target))[0]
	model, P = fit(D, target, split)
	mean_only = np.tile(D[np.concatenate([split["train"], split["val"]])].mean(axis=0), (len(split["test"]), 1))
	assert mean_pearson(D, target, split, P) > mean_pearson(D, target, split, mean_only) + 0.3
	assert all(0 < e <= FAST["max_epochs"] for e in model["best_epochs"])


def test_shuffled_targets_lose_the_signal():
	D, target = synthetic()
	split = gene_splits(len(target))[0]
	_, P = fit(D, target, split)
	_, P_shuffled = fit(D, target, split, shuffle_seed=1)
	assert mean_pearson(D, target, split, P_shuffled) < mean_pearson(D, target, split, P) - 0.3


def test_predictions_do_not_depend_on_test_deltas():
	D, target = synthetic()
	split = gene_splits(len(target))[0]
	_, before = fit(D, target, split)
	D2 = D.copy()
	D2[split["test"]] = np.random.default_rng(5).normal(size=(len(split["test"]), D.shape[1]))
	_, after = fit(D2, target, split)
	assert np.allclose(before, after, atol=1e-6)


def test_run_wires_in_the_mlp():
	D, target = synthetic(n_perts=40, n_genes=100)
	split = gene_splits(len(target))[0]
	log = []
	P = predict_split(D, target, split, "mlp", log=log)
	assert P.shape == (len(split["test"]), D.shape[1]) and len(log) == 1 and len(log[0]) == 5
