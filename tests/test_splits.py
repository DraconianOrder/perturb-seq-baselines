# unit tests for src/splits.py

import json

import numpy as np

from src.splits import gene_splits, save_splits


def test_parts_are_disjoint_and_cover_everything():
	for s in gene_splits(105):
		parts = [set(s["train"].tolist()), set(s["val"].tolist()), set(s["test"].tolist())]
		assert sum(len(p) for p in parts) == 105
		assert set().union(*parts) == set(range(105))
		assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])


def test_sizes():
	s = gene_splits(105)[0]
	assert (len(s["train"]), len(s["val"]), len(s["test"])) == (67, 17, 21)


def test_reproducible_and_different_between_splits():
	a, b = gene_splits(105, seed=0), gene_splits(105, seed=0)
	assert all((x["test"] == y["test"]).all() for x, y in zip(a, b))
	assert not (a[0]["test"] == a[1]["test"]).all()


def test_save_splits_by_name(tmp_path):
	perts = [f"g{i}" for i in range(10)]
	save_splits(gene_splits(10, n_splits=2), perts, tmp_path / "splits.json")
	saved = json.load(open(tmp_path / "splits.json"))
	assert len(saved) == 2 and sorted(saved[0]["train"] + saved[0]["val"] + saved[0]["test"]) == sorted(perts)


def test_every_perturbation_tested_exactly_once():
	tested = np.concatenate([s["test"] for s in gene_splits(105)])
	assert sorted(tested.tolist()) == list(range(105))
