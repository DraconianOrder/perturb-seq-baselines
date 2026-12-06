# end-to-end run of src/run.py on a small synthetic stage1.npz

import numpy as np
import pandas as pd

from src import run


def test_run_end_to_end(tmp_path):
	rng = np.random.default_rng(0)
	n_perts, n_genes = 40, 120
	target_pos = rng.choice(n_genes, size=n_perts, replace=False)
	hvg = np.sort(np.union1d(rng.choice(n_genes, size=60, replace=False), target_pos))
	np.savez_compressed(
		tmp_path / "stage1.npz",
		deltas=rng.normal(size=(n_perts, n_genes)).astype(np.float32),
		perturbations=np.array([f"g{i}" for i in range(n_perts)]),
		genes=np.array([f"gene{i}" for i in range(n_genes)]),
		n_cells=np.full(n_perts, 100),
		target_pos=target_pos,
		genes_provided=hvg,
		genes_controls=hvg,
	)
	run.main(["--stage1", str(tmp_path / "stage1.npz"), "--out", str(tmp_path), "--n-splits", "2", "--no-mlp"])
	summary = pd.read_csv(tmp_path / "baselines_summary_provided.csv")
	assert set(summary["method"]) == {"no_change", "mean", "linear", "linear_shuffled", "truth"}
	assert (tmp_path / "splits_provided.json").exists()
