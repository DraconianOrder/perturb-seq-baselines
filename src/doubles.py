# this test is to see if double permutations are additive
# for every double A+B whose two singles are also in the data, compare
	# observed change = mean(A+B cells) - mean(control cells)
	# additive guess = change(A) + change(B)
# if genes acted independently, every point would sit on y = x

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from adjustText import adjust_text

from src.data import get_singles, load_norman, preprocess, pseudobulk_deltas

MIN_CELLS = 50  # drop doubles with fewer cells than this (noisy means)
N_LABEL = 6  # name this many of the least additive doubles on the plot
RESULTS = Path("results")


def guide_matrix(adata):
	"""0/1 table: one column per guide target, one row per cell."""
	return adata.obs.filter(regex="^guide_").drop(columns=["guide_identity", "guide_ids"])


def group_means(adata, masks):
	"""Mean expression of each group of cells, in one sparse matrix product.

	masks: dict of name -> boolean array over cells.
	Row i of M has 1/n_i on the n_i cells of group i, so (M @ X)[i] is that group's mean.
	"""
	rows = []
	for mask in masks.values():
		w = mask.astype(np.float32)
		rows.append(sp.csr_matrix(w / w.sum()))
	M = sp.vstack(rows).tocsr()
	means = M @ adata.X
	means = means.toarray() if sp.issparse(means) else np.asarray(means)
	return pd.DataFrame(means, index=list(masks), columns=adata.var_names)


def main():
	adata = preprocess(load_norman())
	pert = adata.obs["perturbation_name"].astype(str).to_numpy()
	n_guides = guide_matrix(adata).sum(axis=1).to_numpy()
	singles = set(get_singles(adata))

	# filter for doubles with enough cells and where both singles are in the data
	double_counts = pd.Series(pert[n_guides == 2]).value_counts()
	too_few = double_counts[double_counts < MIN_CELLS]
	double_counts = double_counts[double_counts >= MIN_CELLS]
	pairs = []                                   # (double, gene_a, gene_b)
	for name in sorted(double_counts.index):
		a, b = name.split("+")
		if a in singles and b in singles:
			pairs.append((name, a, b))
	print(f"{len(pairs)} doubles usable; dropped {len(too_few)} with < {MIN_CELLS} cells")

	# find deltas
	masks = {"control": n_guides == 0}
	for d, a, b in pairs:
		masks[d] = (pert == d) & (n_guides == 2)
		masks.setdefault(a, (pert == a) & (n_guides == 1))
		masks.setdefault(b, (pert == b) & (n_guides == 1))
	means = group_means(adata, masks)
	delta = means - means.loc["control"]  # subtract control row from every row

	# check that singles match data.py
	ref, _ = pseudobulk_deltas(adata)
	shared = [n for n in delta.index if n in ref.index]
	assert shared, "no perturbation names in common with pseudobulk_deltas"
	ok = np.allclose(delta.loc[shared, ref.columns], ref.loc[shared], atol=1e-4)
	print(f"singles match pseudobulk_deltas on {len(shared)} perturbations: {ok}")

	# highly variable genes
	# don't include (single) target genes
	if "highly_variable" in adata.var:
		genes = adata.var_names[adata.var["highly_variable"].to_numpy()]
	else:
		genes = adata.var_names

	records, all_obs, all_add = [], [], []
	for d, a, b in pairs:
		keep = genes.difference([a, b])
		obs = delta.loc[d, keep].to_numpy()
		add = (delta.loc[a, keep] + delta.loc[b, keep]).to_numpy()
		records.append({
			"double": d, "gene_a": a, "gene_b": b,
			"n_cells": int(double_counts[d]),
			"pearson": np.corrcoef(obs, add)[0, 1],  # check if the response is the same shape
			"slope": (obs @ add) / (add @ add),  # check if response is same size
			"size_obs": np.linalg.norm(obs),  # overall strength of the double
			"size_add": np.linalg.norm(add),  # strength the additive model expects
			"rel_error": np.linalg.norm(obs - add) / np.linalg.norm(add),  # 0 = perfectly additive
		})
		all_obs.append(obs)
		all_add.append(add)
	table = pd.DataFrame(records).sort_values("rel_error", ascending=False)

	RESULTS.mkdir(exist_ok=True)
	table.to_csv(RESULTS / "doubles_additive.csv", index=False)
	print(table.describe().loc[["mean", "50%", "min", "max"], ["pearson", "slope", "rel_error"]].round(3))
	print(f"slope < 1 (weaker than additive) for {np.mean(table['slope'] < 1):.0%} of doubles")

	# plot figure
	x, y = np.concatenate(all_add), np.concatenate(all_obs)
	fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))

	lim = np.quantile(np.abs(np.r_[x, y]), 0.9995)
	hb = ax1.hexbin(x, y, gridsize=80, bins="log", mincnt=1, cmap="viridis", extent=(-lim, lim, -lim, lim))
	ax1.plot([-lim, lim], [-lim, lim], "k--", lw=1, label="y = x (additive)")
	ax1.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
		xlabel="change(A) + change(B)", ylabel="observed change(A+B)",
		title=f"Every gene in every double ({len(pairs)} doubles)"
	)
	ax1.legend(loc="upper left")
	fig.colorbar(hb, ax=ax1, label="number of (double, gene) points")

	sc = ax2.scatter(table["size_add"], table["size_obs"], c=table["pearson"],
					 cmap="viridis", vmin=0, vmax=1, s=25)
	top = max(table["size_add"].max(), table["size_obs"].max()) * 1.05
	ax2.plot([0, top], [0, top], "k--", lw=1)
	strong = table[table["size_add"] >= 3]  # drop small values (too noisy)
	texts = [ax2.text(r["size_add"], r["size_obs"], r["double"], fontsize=7)
			for _, r in strong.head(N_LABEL).iterrows()]
	ax2.set(xlim=(0, top), ylim=(0, top), aspect="equal",
		xlabel="size of additive prediction  ||A + B||",
		ylabel="size of observed change  ||A+B||",
		title="One dot per double"
	)
	fig.colorbar(sc, ax=ax2, label="Pearson(observed, additive)")

	fig.tight_layout()
	adjust_text(ax2.texts, ax=ax2, arrowprops=dict(arrowstyle="-", color="0.4", lw=0.5))
	out = RESULTS / "doubles_additive.png"
	fig.savefig(out, dpi=200)
	print(f"saved {out} and {RESULTS / 'doubles_additive.csv'}")


if __name__ == "__main__":
	main()
