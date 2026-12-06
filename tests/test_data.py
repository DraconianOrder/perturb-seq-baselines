# unit tests for src/data.py on a small synthetic dataset with the same structure as Norman 2019
# (fast, no download). the checks on the real data are the scripts in tests/

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy
import anndata

from src import data


@pytest.fixture
def toy():
	# raw counts in layers, categorical perturbation names (control, singles, a double),
	# guide indicator columns and provided HVG flags, like the real data
	rng = np.random.default_rng(0)
	names = np.array(["control"] * 50 + ["A"] * 40 + ["B"] * 30 + ["C"] * 3 + ["A+B"] * 20 + ["KIAA1804"] * 25)
	dense = rng.poisson(1.5, size=(len(names), 40)).astype(np.float32)
	dense[:, 0] += 1  # no empty cells
	counts = scipy.sparse.csr_matrix(dense)
	genes = [f"G{i}" for i in range(40)]
	genes[1], genes[2], genes[3], genes[4] = "A", "B", "C", "RP5-862P8.2"
	obs = pd.DataFrame(index=[f"cell{i}" for i in range(len(names))])
	obs["perturbation_name"] = pd.Categorical(names)
	obs["guide_A"] = np.isin(names, ["A", "A+B"]).astype(int)
	obs["guide_B"] = np.isin(names, ["B", "A+B"]).astype(int)
	obs["guide_C"] = (names == "C").astype(int)
	obs["guide_KIAA1804"] = (names == "KIAA1804").astype(int)
	obs["guide_identity"] = "x"
	obs["guide_ids"] = "y"
	var = pd.DataFrame(index=genes)
	var["highly_variable"] = False
	var.iloc[10:20, 0] = True
	adata = anndata.AnnData(X=counts.copy(), obs=obs, var=var)
	adata.layers["counts"] = counts
	return adata


def slow_mean(adata, name):
	# mean of a group the slow way: boolean mask, then mean over rows
	rows = np.flatnonzero(data.perturbation_names(adata) == name)
	return np.asarray(adata.X[rows].mean(axis=0)).ravel()


def test_preprocess_matches_scanpy(toy):
	reference = toy.copy()
	reference.X = reference.layers["counts"].copy()
	sc.pp.normalize_total(reference, target_sum=1e4)
	sc.pp.log1p(reference)
	ref = scipy.sparse.csr_matrix(reference.X)
	ours = data.preprocess(toy.copy()).X
	assert (ours.indptr == ref.indptr).all() and (ours.indices == ref.indices).all()  # same sparsity pattern
	assert np.allclose(ours.data, ref.data)  # default rtol=1e-5, atol=1e-8
	assert ours.dtype == np.float32


def test_preprocess_rows_sum_to_target_after_expm1(toy):
	back = data.preprocess(toy).X.expm1()
	assert np.allclose(np.asarray(back.sum(axis=1)).ravel(), 1e4, rtol=1e-4)


def test_preprocess_keeps_counts_unchanged(toy):
	before = toy.layers["counts"].copy()
	out = data.preprocess(toy)
	after = toy.layers["counts"]
	assert (after != before).nnz == 0  # no entry changed
	assert not np.shares_memory(out.X.data, after.data)  # X is a separate matrix, not an alias


def test_preprocess_rejects_empty_cells():
	counts = scipy.sparse.csr_matrix(np.array([[1.0, 2.0], [0.0, 0.0]], dtype=np.float32))
	adata = anndata.AnnData(X=counts.copy())
	adata.layers["counts"] = counts
	with pytest.raises(ValueError):
		data.preprocess(adata)


def test_get_singles(toy):
	assert data.get_singles(toy) == ["A", "B", "C", "KIAA1804"]  # no control, no double
	assert data.get_singles(toy, min_cells=10) == ["A", "B", "KIAA1804"]


def test_check_guide_columns_passes(toy):
	data.check_guide_columns(toy)


def test_check_guide_columns_catches_wrong_values(toy):
	toy.obs.loc[toy.obs_names[0], "guide_A"] = 2
	with pytest.raises(AssertionError):
		data.check_guide_columns(toy)


def test_check_guide_columns_catches_wrong_gene(toy):
	cell = toy.obs_names[50]  # labelled "A", now given B's guide instead
	toy.obs.loc[cell, "guide_A"] = 0
	toy.obs.loc[cell, "guide_B"] = 1
	with pytest.raises(AssertionError):
		data.check_guide_columns(toy)


def test_pseudobulk_deltas_match_slow_way(toy):
	adata = data.preprocess(toy)
	deltas, cells_per_perturb = data.pseudobulk_deltas(adata)
	assert list(deltas.index) == ["A", "B", "C", "KIAA1804"]
	assert deltas.to_numpy().dtype == np.float32
	control_mean = slow_mean(adata, "control")
	for p in deltas.index:
		assert np.allclose(deltas.loc[p].to_numpy(), slow_mean(adata, p) - control_mean, atol=1e-5)
	assert cells_per_perturb["A"] == 40 and cells_per_perturb["KIAA1804"] == 25


def test_target_positions(toy):
	pos = data.target_positions(["A", "KIAA1804"], toy.var_names)
	assert toy.var_names[pos[0]] == "A" and toy.var_names[pos[1]] == "RP5-862P8.2"  # NAME_FIXES applied
	with pytest.raises(KeyError):
		data.target_positions(["NOT_A_GENE"], toy.var_names)


def test_target_check():
	deltas = pd.DataFrame([[5.0, 1.0, 2.0], [0.1, 0.5, -0.3]], index=["p", "q"], columns=["g0", "g1", "g2"])
	check = data.target_check(deltas, np.array([0, 2]))
	assert check.loc["p", "rank_from_top"] == 1 and check.loc["p", "target_delta"] == 5.0
	assert check.loc["q", "rank_from_top"] == 3 and check.loc["q", "target_delta"] == pytest.approx(-0.3)


def test_target_diagnostics_agree_with_deltas(toy):
	adata = data.preprocess(toy)
	deltas, _ = data.pseudobulk_deltas(adata)
	perts = list(deltas.index)
	pos = data.target_positions(perts, adata.var_names)
	diag = data.target_diagnostics(adata, perts, pos)
	assert list(diag.index) == perts
	assert np.allclose(diag["delta"], data.target_check(deltas, pos)["target_delta"], atol=1e-5)
	assert diag.loc["A", "n_pert"] == 40 and diag.loc["A", "n_ctrl"] == 50
	assert (diag["se"] > 0).all() and diag["ctrl_mean_percentile"].between(0, 1).all()


@pytest.mark.parametrize("source", ["provided", "controls"])
def test_select_genes_forces_targets(toy, source):
	adata = data.preprocess(toy)
	keep = data.select_genes(adata, np.array([1, 2]), source=source, n_top_genes=8)
	assert {1, 2} <= set(keep.tolist())
	assert (np.diff(keep) > 0).all()  # sorted, no repeats
	if source == "provided":
		assert set(keep.tolist()) == set(range(10, 20)) | {1, 2}


def test_stage1_report_runs(toy, tmp_path):
	adata = data.preprocess(toy)
	data.stage1_report(adata, out_dir=tmp_path, min_cells=10, n_top_genes=8)
	saved = np.load(tmp_path / "stage1.npz")
	assert saved["deltas"].shape == (3, 40)  # A, B, KIAA1804 (C has only 3 cells)
	assert (tmp_path / "target_diagnostics.csv").exists()
