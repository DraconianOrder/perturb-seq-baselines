# writing and testing the function to create the pseudobulk deltas

import numpy as np
import pandas as pd
import pertpy as pt
import scanpy as sc
import matplotlib.pyplot as plt
import scipy
import anndata


def pseudobulk_deltas(adata):
	# get singles
	data_copy = adata.obs.copy().filter(regex=("guide.*"))
	data_copy = data_copy.copy().drop(["guide_identity", "guide_ids"], axis=1)
	s = (data_copy.sum(axis=1) == 1)
	r = adata.obs["perturbation_name"][s].value_counts()
	t = r = r[r != 0]
	print(t)
	print(t.index)
	print(t.index.tolist())

	# set up boolean masks
	control = adata.obs["perturbation_name"] == "control"
	single = adata.obs["perturbation_name"].isin(t.index.tolist())
	cns = adata.obs["perturbation_name"].isin(t.index.tolist() + ["control"])
	# find positions of controls, singles, and combined
	control_pos = np.flatnonzero(control)
	single_pos = np.flatnonzero(single)
	positions = np.flatnonzero(cns)
	print(control_pos)
	print(single_pos)
	# group perturbations alphabetically
	print(adata.obs[single]["perturbation_name"])
	print(np.unique(adata.obs[single]["perturbation_name"], return_inverse=True, return_counts=True))
	print(np.unique(adata.obs[control]["perturbation_name"], return_inverse=True, return_counts=True))
	perts, inverse, counts = np.unique(adata.obs[cns]["perturbation_name"], return_inverse=True, return_counts=True)
	# check perturbation labels are matched correctly
	print((adata.obs["perturbation_name"].to_numpy()[positions] == perts[inverse]).all())
	# set up membership matrix
	row_ind = inverse
	col_ind = positions
	n_g = counts[inverse]
	data = (1 / n_g).astype("float32")
	shape = (len(perts), adata.n_obs)
	M = scipy.sparse.csr_matrix((data, (row_ind, col_ind)), shape=shape)
	# check rows of M sum to 1
	print(np.asarray(M.sum(axis=1)).ravel())
	T = M @ adata.X
	# check T was formed correctly
	print(T.dtype)
	print(adata.obs["n_genes"])
	print(T.shape)
	# check the matrix multiplication correctly calculated the mean for a few random test perturbations
	mask = np.flatnonzero(adata.obs["perturbation_name"] == "ARID1A")
	print(np.allclose(adata.X[mask].mean(axis=0), np.asarray(T[np.flatnonzero(perts == "ARID1A")].todense())))
	mask = np.flatnonzero(adata.obs["perturbation_name"] == "CDKN1B")
	print(np.allclose(adata.X[mask].mean(axis=0), np.asarray(T[np.flatnonzero(perts == "CDKN1B")].todense())))
	mask = np.flatnonzero(adata.obs["perturbation_name"] == "C3orf72")
	print(np.allclose(adata.X[mask].mean(axis=0), np.asarray(T[np.flatnonzero(perts == "C3orf72")].todense())))

	# subtract the control means by subtracting the control row and then deleting that row
	T = T.toarray()
	control_index = np.flatnonzero(perts == "control")[0]  # the index of the control row
	keep = np.arange(len(perts)) != control_index  # boolean mask
	deltas = T[keep] - T[control_index]

	# package deltas into dataframe
	df = pd.DataFrame(deltas, perts[keep], adata.var_names)
	s = pd.DataFrame(counts[keep])

	return df, s


if __name__ == "__main__":
	adata = pt.dt.norman_2019()
	pseudobulk_deltas(adata)
