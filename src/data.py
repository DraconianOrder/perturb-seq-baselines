import numpy as np
import pandas as pd
import pertpy as pt
import scanpy as sc
import matplotlib.pyplot as plt
import scipy
import anndata


def load_norman() -> anndata.AnnData:
	return pt.dt.norman_2019()


def preprocess(adata) -> anndata.AnnData:
	# first checked if adata.X is raw or already preprocessed - in tests/
	# now manually log-normalise the raw counts
	data_copy_hand = adata.layers["counts"].copy()
	data_copy_hand.data = (1e4 * data_copy_hand.data / np.repeat(data_copy_hand.sum(axis=1), np.diff(data_copy_hand.indptr))[0]).A.ravel()
	data_copy_hand = data_copy_hand.log1p()
	adata.X = data_copy_hand.copy()
	adata.obs["position"] = range(adata.obs.shape[0])
	return adata


def pseudobulk_deltas(adata) -> tuple[pd.DataFrame, pd.DataFrame]:
	# for the 105 singles - identified in tests/
	# get singles
	data_copy = adata.obs.copy().filter(regex=("guide.*"))
	data_copy = data_copy.copy().drop(["guide_identity", "guide_ids"], axis=1)
	s = (data_copy.sum(axis=1) == 1)
	r = adata.obs["perturbation_name"][s].value_counts()
	t = r = r[r != 0]

	# set up boolean masks
	control = adata.obs["perturbation_name"] == "control"
	single = adata.obs["perturbation_name"].isin(t.index.tolist())
	cns = adata.obs["perturbation_name"].isin(t.index.tolist() + ["control"])
	# find positions of controls, singles, and combined
	control_pos = np.flatnonzero(control)
	single_pos = np.flatnonzero(single)
	positions = np.flatnonzero(cns)
	# group perturbations alphabetically
	perts, inverse, counts = np.unique(adata.obs[cns]["perturbation_name"], return_inverse=True, return_counts=True)

	# set up membership matrix
	row_ind = inverse
	col_ind = positions
	n_g = counts[inverse]
	data = (1 / n_g).astype("float32")
	shape = (len(perts), adata.n_obs)
	M = scipy.sparse.csr_matrix((data, (row_ind, col_ind)), shape=shape)

	# multiply matrices. convert sparse to dense
	T = (M @ adata.X).toarray()

	# subtract the control means by subtracting the control row and then deleting that row
	control_index = np.flatnonzero(perts == "control")[0]  # the index of the control row
	keep = np.arange(len(perts)) != control_index  # boolean mask
	deltas = T[keep] - T[control_index]

	# package deltas into dataframe
	df = pd.DataFrame(deltas, perts[keep], adata.var_names)
	s = pd.DataFrame(counts[keep])

	return df, s


if __name__ == "__main__":
	adata = load_norman()
	adata = preprocess(adata)
	deltas, cells_per_perturb = pseudobulk_deltas(adata)
