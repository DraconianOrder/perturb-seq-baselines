# unit tests for src/metrics.py

import numpy as np
import pandas as pd
import pytest

from src import metrics


def test_truth_vs_itself_is_perfect():
	rng = np.random.default_rng(0)
	y = rng.normal(size=100)
	m = metrics.perturbation_metrics(y, y, target=3)
	for label in ("with_target", "without_target"):
		assert m[f"mse_{label}"] == 0
		assert m[f"pearson_{label}"] == pytest.approx(1)
		assert m[f"pearson_top20_{label}"] == pytest.approx(1)


def test_pearson_undefined_for_constant_prediction():
	assert np.isnan(metrics.pearson(np.arange(5.0), np.zeros(5)))
	assert metrics.pearson(np.arange(5.0), 2 * np.arange(5.0) + 1) == pytest.approx(1)
	assert metrics.pearson(np.arange(5.0), -np.arange(5.0)) == pytest.approx(-1)


def test_without_target_drops_only_the_target():
	y_true = np.array([10.0, 1.0, 2.0, 3.0])
	y_pred = np.array([0.0, 1.0, 2.0, 3.0])  # perfect except at the target (index 0)
	m = metrics.perturbation_metrics(y_true, y_pred, target=0, n_top=2)
	assert m["mse_with_target"] == pytest.approx(100 / 4)
	assert m["mse_without_target"] == 0


def test_top_genes_are_the_largest_true_changes():
	y_true = np.array([0.0, -5.0, 0.1, 4.0, 0.2, -0.1])
	y_pred = np.array([9.0, -5.0, 9.0, 4.0, 9.0, 9.0])  # right only on the two big changes (|-5|, |4|)
	m = metrics.perturbation_metrics(y_true, y_pred, target=0, n_top=2)
	assert m["pearson_top2_without_target"] == pytest.approx(1)


def test_bootstrap_ci_contains_mean_and_ignores_nans():
	v = np.r_[np.random.default_rng(1).normal(1.0, 0.5, size=200), np.nan]
	mean, lo, hi = metrics.bootstrap_ci(v)
	assert lo < mean < hi
	assert mean == pytest.approx(np.nanmean(v))
	assert all(np.isnan(metrics.bootstrap_ci([np.nan, np.nan])))


def test_summarise_counts_each_perturbation_once():
	# p1 is in the test set of two splits; it should be averaged first, not counted twice
	per_pert = pd.DataFrame({
		"split": [0, 1, 0],
		"perturbation": ["p1", "p1", "p2"],
		"method": ["m", "m", "m"],
		"score": [1.0, 3.0, 10.0],
	})
	row = metrics.summarise(per_pert, ["score"], n_boot=200).iloc[0]
	assert row["mean"] == pytest.approx((2.0 + 10.0) / 2)
	assert row["n_perts"] == 2


def test_paired_difference():
	# method beats ref by exactly 0.1 on every perturbation (p1 averaged over two splits first)
	per_pert = pd.DataFrame({
		"split": [0, 1, 0, 1, 0, 0],
		"perturbation": ["p1", "p1", "p1", "p1", "p2", "p2"],
		"method": ["a", "a", "ref", "ref", "a", "ref"],
		"score": [0.6, 0.8, 0.5, 0.7, 0.3, 0.2],
	})
	mean, lo, hi, better, tied = metrics.paired_difference(per_pert, "a", "ref", "score", n_boot=200)
	assert mean == pytest.approx(0.1) and lo == pytest.approx(0.1) and hi == pytest.approx(0.1)
	assert better == 1.0 and tied == 0.0


def test_paired_difference_counts_ties_separately():
	per_pert = pd.DataFrame({
		"split": [0, 0, 0, 0, 0, 0],
		"perturbation": ["p1", "p1", "p2", "p2", "p3", "p3"],
		"method": ["a", "ref", "a", "ref", "a", "ref"],
		"score": [0.5, 0.5, 0.7, 0.6, 0.2, 0.3],  # p1 tie, p2 win, p3 loss
	})
	_, _, _, better, tied = metrics.paired_difference(per_pert, "a", "ref", "score", n_boot=200)
	assert better == pytest.approx(1 / 3) and tied == pytest.approx(1 / 3)
