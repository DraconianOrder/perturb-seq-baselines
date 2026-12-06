# this test is to verify that for most perturbations, the target genes are highly expressed
# evidence that pseudobulk_deltas() function formed the deltas matrix properly

import numpy as np
import pandas as pd
import pertpy as pt
import scanpy as sc
import matplotlib.pyplot as plt
import scipy
import anndata
import data

adata = pt.dt.norman_2019()


def get_singles(adata) -> pd.Series:
	data_copy = adata.obs.copy().filter(regex=("guide.*"))
	data_copy = data_copy.copy().drop(["guide_identity", "guide_ids"], axis=1)
	s = (data_copy.sum(axis=1) == 1)
	r = adata.obs["perturbation_name"][s].value_counts()
	t = r = r[r != 0]
	return t

print(adata.var)
print(adata.var.index)
print(adata.obs.columns)
print(adata.var_names)
print(adata.var_names.is_unique)
singles = get_singles(adata)
print(singles.index.isin(adata.var_names).all())

# find genes in adata.var_names that don't directly correspond to perturbation names
# these were "C19orf26", "KIAA1804", and "C3orf72"
not_match = singles[~singles.index.isin(adata.var_names)]
print(not_match)
# test newer/alternative names to see if they're present
# C19orf26 -> CBARP
# C3orf72 -> FOXL2NB
print("CBARP" in adata.var_names)
print("MAP3K21" in adata.var_names)
print("MLK4" in adata.var_names)
print("dJ862P8.3" in adata.var_names)
print("FOXL2NB" in adata.var_names)
# can't seem to find KIAA1804 - try searching in adata.var now instead of just adata.var_names
# found it - stored under "RP5-862P8.2"
pattern = r"KIAA1804|MAP3K21|MLK4|ENSG00000143674|dJ862P8"
mask = adata.var.astype(str).apply(lambda col: col.str.contains(pattern, case=False, na=False)).any(axis=1)
mask |= adata.var_names.str.contains(pattern, case=False)
print(adata.var.loc[mask])


# this is just to verify that guide columns match with singles
temp = adata.obs.columns.tolist()
temp = [i for i in temp if "guide" in i]
temp.remove("guide_identity")
temp.remove("guide_ids")
temp = [i.split("_")[1] for i in temp]
print(singles.index.isin(temp).all())

deltas, _ = data.pseudobulk_deltas(adata)

cns = adata.obs["perturbation_name"].isin(singles.index.tolist() + ["control"])
perts, inverse, counts = np.unique(adata.obs[cns]["perturbation_name"], return_inverse=True, return_counts=True)

x = adata.var.index.get_indexer(perts)
print(x)

# filter for deltas that correspond to each perturbation gene
print(len(x))
print(deltas.shape)
not_match = not_match.index.tolist() + ["control"]
print(not_match)
print(perts)
print(len(perts))
print(np.where(~np.isin(perts, not_match)))
print(len(np.asarray(np.where(~np.isin(perts, not_match))).ravel()))
target_gene_deltas = deltas.to_numpy()[np.asarray(np.where(~np.isin(perts, not_match))).ravel(), x[np.where(x != -1)]]
print(target_gene_deltas)
print(len(target_gene_deltas))
# check the stats of the deltas - would expect the median to be positive
print(target_gene_deltas.min())
print(target_gene_deltas.max())
print(np.median(target_gene_deltas))

# characterise the genes that have a negative delta
# "CELF2" and "CKS1B"
print(np.where(target_gene_deltas <= 0))
temp = perts[~np.isin(perts, not_match)]
print(temp[np.where(target_gene_deltas <= 0)])

# check the ranks of each target-gene delta
# we'd expect them to rank very highly out of 19018
print(deltas.iloc[np.asarray(np.where(~np.isin(perts, not_match))).ravel()])
ranks = scipy.stats.rankdata(deltas.iloc[np.asarray(np.where(~np.isin(perts, not_match))).ravel()], axis=1)
print(ranks)
print(len(ranks))
print(len(ranks[0]))
x = ranks[np.arange(len(ranks)), x[np.where(x != -1)]]
print(x)
print(x.min())
print(x.max())
print(np.median(x))


# investigate the genes with negative delta: CELF2 and CKS1B
def target_diagnostics(X, labels, perturbations: list[str], pos: np.ndarray, control_mean: np.ndarray) -> pd.DataFrame:
	# ctrl_mean_percentile: 0.98 = higher than 98% of genes)
	# frac_epxr: the fraction of cells with non-zero expression
	# se: standard error (Welch: sqrt(v1/n1 + v2/n2));
	# z = delta / se (how many standard errors away from 'no change').
	labels = np.asarray(labels).astype(str)
	T = X[:, pos].toarray().astype(np.float64)  # cells x targets (small: ~111k x 105); column j = target of perturbation j
	ctrl = T[labels == "control"]
	rows = []
	for j, p in enumerate(perturbations):
		pert, c = T[labels == p, j], ctrl[:, j]
		delta = float(pert.mean() - c.mean())
		se = float(np.sqrt(pert.var(ddof=1) / len(pert) + c.var(ddof=1) / len(c)))
		rows.append(
			{
				"perturbation": p,
				"n_pert": len(pert),
				"n_ctrl": len(c),
				"mean_ctrl": float(c.mean()),
				"ctrl_mean_percentile": float((control_mean < control_mean[pos[j]]).mean()),
				"frac_expr_ctrl": float((c > 0).mean()),
				"frac_expr_pert": float((pert > 0).mean()),
				"delta": delta,
				"se": se,
				"z": delta / se,
			}
		)
	return pd.DataFrame(rows).set_index("perturbation")


print(target_diagnostics)
# CKS1B expressed at high levels in control cells. z = −3.6
# CELF2 expressed at high levels in control cells. z = −0.7
