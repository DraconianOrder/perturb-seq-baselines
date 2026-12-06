# end-to-end check of src/report.py on a small synthetic run

import numpy as np

from src import report, run
from tests.test_models import synthetic


def test_report_writes_tables(tmp_path):
	D, target = synthetic(n_perts=40, n_genes=100)
	np.savez_compressed(
		tmp_path / "stage1.npz", deltas=D, perturbations=np.array([f"g{i}" for i in range(40)]),
		genes=np.array([f"gene{i}" for i in range(100)]), n_cells=np.full(40, 100), target_pos=target,
		genes_provided=np.arange(100), genes_controls=np.arange(100),
	)
	run.main(["--stage1", str(tmp_path / "stage1.npz"), "--out", str(tmp_path), "--no-mlp"])
	report.main(["--results", str(tmp_path)])
	text = (tmp_path / "results_table.md").read_text()
	assert "Provided gene set (40 held-out perturbations)" in text
	assert "| Low-rank linear |" in text and "| No change | n/a |" in text
