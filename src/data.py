import numpy as np
import pandas as pd
import pertpy as pt
import scanpy as sc
import scipy
import anndata
from pathlib import Path


# perturbation names that use an older gene symbol than adata.var_names
# keys: name in obs["perturbation_name"], values: name in var_names
NAME_FIXES = {
	"C19orf26": "CBARP",
	"C3orf72": "FOXL2NB",
	"KIAA1804": "RP5-862P8.2",  # matched by Ensembl ID ENSG00000143674 (HGNC symbol: MAP3K21)
}


def load_norman() -> anndata.AnnData:
	return pt.dt.norman_2019()


def perturbation_names(adata) -> np.ndarray:
	# perturbation_name as a plain numpy string array (the obs column is categorical)
	return adata.obs["perturbation_name"].to_numpy().astype(str)


def preprocess(adata, target_sum=1e4) -> anndata.AnnData:
	# first checked if adata.X is raw or already preprocessed - in tests/preprocessing.py
	# the provided X is log1p(counts normalised to 1e4 per cell), so rebuild it from the raw counts
	# ourselves and overwrite adata.X. the counts layer is never modified: we work on one copy of it
	X = scipy.sparse.csr_matrix(adata.layers["counts"], dtype=np.float32, copy=True)
	totals = np.asarray(X.sum(axis=1, dtype=np.float64)).ravel()  # total counts per cell
	if (totals <= 0).any():
		raise ValueError("a cell has zero total counts")
	scale = (target_sum / totals).astype(np.float32)  # one scale factor per cell
	# X.data holds the stored values row by row, so repeat each cell's factor once per stored value in its row
	X.data *= np.repeat(scale, np.diff(X.indptr))
	np.log1p(X.data, out=X.data)  # log1p(0) = 0, so only the stored values change
	adata.X = X
	return adata


def get_singles(adata, min_cells=1) -> list:
	# singles are the cells with exactly one active guide indicator column - found 105 in tests/singles_doubles.py
	guides = adata.obs.filter(regex="^guide_").drop(["guide_identity", "guide_ids"], axis=1)
	single = guides.sum(axis=1) == 1
	counts = adata.obs["perturbation_name"][single].value_counts()
	counts = counts[counts >= max(min_cells, 1)]  # value_counts also lists categories with 0 cells
	return sorted(counts.index.tolist())


def check_guide_columns(adata) -> None:
	# cell by cell: indicator values are only 0/1, and 0 active guides <=> control,
	# 1 <=> single (and it is the cell's own perturbation), 2 <=> double ("+" in the name)
	names = perturbation_names(adata)
	guides = adata.obs.filter(regex="^guide_").drop(["guide_identity", "guide_ids"], axis=1)
	block = guides.to_numpy()
	assert set(np.unique(block).tolist()) <= {0, 1}, "indicator columns hold values other than 0/1"
	n_active = block.sum(axis=1)
	control = names == "control"
	double = np.char.find(names, "+") >= 0
	single = ~control & ~double
	assert ((n_active == 0) == control).all(), "control <=> 0 active guides violated"
	assert ((n_active == 2) == double).all(), "double <=> 2 active guides violated"
	assert ((n_active == 1) == single).all(), "single <=> 1 active guide violated"
	genes = np.array([c[len("guide_"):] for c in guides.columns])
	assert (genes[block[single].argmax(axis=1)] == names[single]).all(), "active guide column differs from perturbation_name"


def pseudobulk_deltas(adata, min_cells=1) -> tuple[pd.DataFrame, pd.Series]:
	# for the 105 singles - identified in tests/singles_doubles.py
	singles = get_singles(adata, min_cells)

	# set up boolean mask for control and single cells, and find their positions (row numbers in X)
	cns = adata.obs["perturbation_name"].isin(singles + ["control"])
	positions = np.flatnonzero(cns)
	# group perturbations alphabetically: inverse gives each included cell its group code
	perts, inverse, counts = np.unique(adata.obs[cns]["perturbation_name"], return_inverse=True, return_counts=True)

	# set up membership matrix: one row per group, one column per cell, entry 1/n_g for each included cell
	row_ind = inverse
	col_ind = positions
	n_g = counts[inverse]  # size of each included cell's group
	data = (1 / n_g).astype("float32")  # float32 so that M @ X stays float32 (no float64 copy of X)
	shape = (len(perts), adata.n_obs)
	M = scipy.sparse.csr_matrix((data, (row_ind, col_ind)), shape=shape)

	# multiply matrices: row g of M @ X is the mean of group g. convert sparse to dense (only 106 rows)
	T = (M @ adata.X).toarray()

	# subtract the control means by subtracting the control row and then deleting that row
	control_index = np.flatnonzero(perts == "control")[0]  # the index of the control row
	keep = np.arange(len(perts)) != control_index  # boolean mask
	deltas = T[keep] - T[control_index]

	# package deltas into dataframe, and cells per perturbation into a series with the same index
	df = pd.DataFrame(deltas, perts[keep], adata.var_names)
	s = pd.Series(counts[keep], perts[keep], name="n_cells")

	return df, s


def target_positions(perts, var_names) -> np.ndarray:
	# column position in X of each perturbation's own target gene (applying NAME_FIXES)
	var_names = pd.Index(var_names)
	assert var_names.is_unique, "var_names must be unique"
	targets = [NAME_FIXES.get(p, p) for p in perts]
	pos = var_names.get_indexer(targets)  # -1 where a name is missing
	missing = [p for p, i in zip(perts, pos) if i < 0]
	if missing:
		raise KeyError(f"targets not found in var_names: {missing}")
	if len(set(pos.tolist())) != len(pos):
		raise ValueError("two perturbations map to the same gene")
	return pos


def target_check(deltas, pos) -> pd.DataFrame:
	# own-target delta, and its rank within the perturbation's row (rank 1 = largest delta in that row)
	D = deltas.to_numpy()
	own = D[np.arange(len(D)), pos]  # one entry per row: the target's delta
	rank_from_top = (D > own[:, None]).sum(axis=1) + 1  # genes with a bigger delta, plus 1
	return pd.DataFrame({"target_delta": own, "rank_from_top": rank_from_top}, index=deltas.index)


def target_diagnostics(adata, perts, pos) -> pd.DataFrame:
	# for each perturbation, statistics about its OWN target gene, to explain targets that do not go up:
	# cells in each group, the target's level in control cells and where it sits among all genes
	# (0.98 = higher than 98% of genes), fraction of cells expressing it, the delta, its standard error
	# (Welch: sqrt(v1/n1 + v2/n2)) and z = delta / se (standard errors away from "no change")
	names = perturbation_names(adata)
	control = names == "control"
	T = adata.X[:, pos].toarray().astype(np.float64)  # cells x targets (small); column j = target of perts[j]
	control_mean = np.asarray(adata.X[np.flatnonzero(control)].mean(axis=0)).ravel()  # every gene, for the percentile
	rows = []
	for j, p in enumerate(perts):
		pert, ctrl = T[names == p, j], T[control, j]
		delta = pert.mean() - ctrl.mean()
		se = np.sqrt(pert.var(ddof=1) / len(pert) + ctrl.var(ddof=1) / len(ctrl))
		rows.append({
			"perturbation": p,
			"n_pert": len(pert),
			"n_ctrl": len(ctrl),
			"mean_ctrl": ctrl.mean(),
			"ctrl_mean_percentile": (control_mean < control_mean[pos[j]]).mean(),
			"frac_expr_ctrl": (ctrl > 0).mean(),
			"frac_expr_pert": (pert > 0).mean(),
			"delta": delta,
			"se": se,
			"z": delta / se,
		})
	return pd.DataFrame(rows).set_index("perturbation")


def hvg_table(adata, **kwargs) -> pd.DataFrame:
	# highly variable gene table without writing into adata.var
	# (by default the function writes into adata.var and returns None; the argument that returns
	# the table instead is out=True in newer scanpy and inplace=False in older versions)
	try:
		table = sc.pp.highly_variable_genes(adata, out=True, **kwargs)
	except TypeError:
		table = sc.pp.highly_variable_genes(adata, inplace=False, **kwargs)
	assert isinstance(table, pd.DataFrame), "expected a table back from highly_variable_genes"
	return table


def select_genes(adata, pos, source="provided", n_top_genes=5000) -> np.ndarray:
	# column positions of the genes kept for modelling: HVGs plus every target gene
	# source="provided": the dataset's own 5000 flags (computed on all cells)
	# source="controls": recompute HVGs on control cells only (uses no perturbation information)
	if source == "provided":
		keep = adata.var["highly_variable"].to_numpy(dtype=bool).copy()
	elif source == "controls":
		control = np.flatnonzero(perturbation_names(adata) == "control")
		table = hvg_table(anndata.AnnData(X=adata.X[control]), n_top_genes=n_top_genes, flavor="seurat")
		keep = table["highly_variable"].to_numpy().copy()
	else:
		raise ValueError("source must be 'provided' or 'controls'")
	keep[pos] = True  # force every target gene in
	return np.flatnonzero(keep)


def stage1_report(adata, out_dir="results", min_cells=50, n_top_genes=5000) -> None:
	# runs the stage 1 checks on a preprocessed adata, prints the numbers to report and saves the results
	# min_cells: floor on cells per perturbation (standard error of a mean shrinks as 1/sqrt(n)). none are dropped at 50
	out_dir = Path(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	check_guide_columns(adata)
	print("[ok] guide indicator columns agree with perturbation_name")

	deltas, cells_per_perturb = pseudobulk_deltas(adata, min_cells)
	n_min, n_med, n_max = cells_per_perturb.min(), int(cells_per_perturb.median()), cells_per_perturb.max()
	print(f"[ok] deltas: {deltas.shape[0]} perturbations x {deltas.shape[1]} genes, cells per perturbation {n_min}/{n_med}/{n_max}")

	# target-gene sanity check
	pos = target_positions(list(deltas.index), adata.var_names)
	check = target_check(deltas, pos)
	print("\nown-target delta and rank (rank 1 = largest delta in that perturbation's row):")
	print(check.describe().loc[["min", "50%", "max"]].round(3).to_string())
	for k in (1, 10, 100):
		print(f"  target within the top {k} genes: {(check['rank_from_top'] <= k).sum()} of {len(check)}")

	# why did some targets not go up? diagnostics for every target, saved; the weakest ten printed
	diag = target_diagnostics(adata, list(deltas.index), pos)
	diag.to_csv(out_dir / "target_diagnostics.csv")
	weakest = check.sort_values("target_delta").index[:10]
	print("\ndiagnostics for the 10 weakest targets (z = delta / standard error):")
	print(diag.loc[weakest].round(3).to_string())
	print(f"  targets with delta / SE below 3: {(diag['z'] < 3).sum()} of {len(diag)}")

	# gene selection: provided flags vs control-only HVGs (targets forced into both)
	provided = select_genes(adata, pos, source="provided")
	controls = select_genes(adata, pos, source="controls", n_top_genes=n_top_genes)
	overlap = len(set(provided.tolist()) & set(controls.tolist()))
	print(f"\ngene sets (targets forced in): provided = {len(provided)}, controls-only = {len(controls)}, overlap = {overlap}")

	# save everything stage 2 needs
	np.savez_compressed(
		out_dir / "stage1.npz",
		deltas=deltas.to_numpy(),
		perturbations=np.array(deltas.index, dtype=str),
		genes=np.array(adata.var_names, dtype=str),
		n_cells=cells_per_perturb.to_numpy(),
		target_pos=pos,
		genes_provided=provided,
		genes_controls=controls,
	)
	print(f"\nsaved {out_dir / 'stage1.npz'} and {out_dir / 'target_diagnostics.csv'}")


if __name__ == "__main__":
	adata = load_norman()
	adata = preprocess(adata)
	stage1_report(adata)
