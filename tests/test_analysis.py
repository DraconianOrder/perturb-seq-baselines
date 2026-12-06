# tests for src/analysis.py: effect sizes, the per-perturbation table, and an end-to-end run on synthetic results

import numpy as np
import pandas as pd

from src import analysis, run
from tests.test_models import synthetic


def test_effect_size_is_rms_without_target():
	D = np.array([[3.0, 4.0, 100.0], [1.0, 1.0, 1.0]])
	assert np.allclose(analysis.effect_sizes(D, np.array([2, 0])), [np.sqrt((9 + 16) / 2), 1.0])


def test_end_to_end(tmp_path):
	D, target = synthetic(n_perts=40, n_genes=150)
	np.savez_compressed(
		tmp_path / "stage1.npz", deltas=D, perturbations=np.array([f"g{i}" for i in range(40)] ),
		genes=np.array([f"gene{i}" for i in range(150)]), n_cells=np.full(40, 100), target_pos=target,
		genes_provided=np.arange(150), genes_controls=np.arange(150),
	)
	run.main(["--stage1", str(tmp_path / "stage1.npz"), "--out", str(tmp_path), "--n-splits", "3", "--no-mlp"])
	analysis.main(["--stage1", str(tmp_path / "stage1.npz"), "--results", str(tmp_path)])
	table = pd.read_csv(tmp_path / "per_perturbation_provided.csv", index_col=0)
	assert (tmp_path / "figure_error_vs_effect_provided.png").exists()
	# effect size squared is exactly the no-change baseline's MSE for the same perturbation
	per_pert = pd.read_csv(tmp_path / "baselines_per_perturbation_provided.csv")
	no_change = per_pert[per_pert["method"] == "no_change"].groupby("perturbation")["mse_without_target"].mean()
	assert np.allclose(table["effect_size"] ** 2, no_change.loc[table.index], rtol=1e-4)
	assert set(table.index) == set(per_pert["perturbation"])  # only perturbations that were held out
	assert "gain_over_mean_linear" in table and "pearson_without_target_mlp" not in table
