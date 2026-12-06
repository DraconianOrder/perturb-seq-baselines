# testing the function that creates the pseudobulk deltas (src/data.py) against the slow way

import numpy as np
import pandas as pd
import pertpy as pt
import scanpy as sc
import matplotlib.pyplot as plt
import scipy
import anndata

from src.data import pseudobulk_deltas, perturbation_names


if __name__ == "__main__":
	adata = pt.dt.norman_2019()
	deltas, cells_per_perturb = pseudobulk_deltas(adata)

	# check the deltas were formed correctly
	print(deltas.shape)  # (105, 19018)
	print(deltas.to_numpy().dtype)  # float32
	print(cells_per_perturb.min(), cells_per_perturb.median(), cells_per_perturb.max())  # 113 494 1954

	# check the matrix multiplication correctly calculated the deltas for a few test perturbations
	# (slow way: boolean mask, mean over rows, minus the control mean). explicit atol because deltas sit near 0
	names = perturbation_names(adata)
	control_mean = np.asarray(adata.X[np.flatnonzero(names == "control")].mean(axis=0)).ravel()
	for p in ["ARID1A", "CDKN1B", "C3orf72"]:
		mask = np.flatnonzero(names == p)
		slow = np.asarray(adata.X[mask].mean(axis=0)).ravel() - control_mean
		print(p, np.allclose(deltas.loc[p].to_numpy(), slow, atol=1e-5))
