import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw straight to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.run import load_stage1

# one colour AND one marker shape per method, so the figure still reads in greyscale or for colour-blind readers
STYLE = {
	"mean": ("#257de0", "o", "Mean baseline"),
	"linear": ("#f47230", "s", "Low-rank linear"),
	"mlp": ("#00b894", "^", "MLP"),
}
WATCH = ("CKS1B", "CELF2")  # targets that did not go up in stage 1


def effect_sizes(D, target) -> np.ndarray:
	# size of each perturbation's true effect: root mean square of its delta over genes, target excluded.
	# predicting "no change" leaves the whole delta as error, so effect size squared = the no-change baseline's MSE
	D = np.asarray(D, dtype=np.float64)
	keep = np.ones(D.shape, dtype=bool)
	keep[np.arange(len(D)), target] = False
	return np.sqrt((D ** 2 * keep).sum(axis=1) / keep.sum(axis=1))


def per_perturbation_table(per_pert, D, target, perts, diagnostics=None) -> pd.DataFrame:
	# one row per perturbation that was held out at least once: its effect size, how many splits tested it, and each
	# method's metrics averaged over those splits (the same averaging the bootstrap uses)
	cols = ["pearson_without_target", "mse_without_target"]
	methods = [m for m in STYLE if m in set(per_pert["method"])]
	wide = per_pert[per_pert["method"].isin(methods)].groupby(["perturbation", "method"])[cols].mean().unstack("method")
	wide.columns = [f"{metric}_{method}" for metric, method in wide.columns]
	times = per_pert[per_pert["method"] == "mean"].groupby("perturbation").size().rename("times_tested")
	table = pd.DataFrame({"effect_size": effect_sizes(D, target)}, index=pd.Index(perts, name="perturbation"))
	table = table.join(times, how="inner").join(wide, how="inner")
	for m in methods:
		if m != "mean":
			# positive = the model correlates better with the truth than the mean baseline does, for this perturbation
			table[f"gain_over_mean_{m}"] = table[f"pearson_without_target_{m}"] - table["pearson_without_target_mean"]
	if diagnostics is not None:
		# stage 1's target diagnostics: did the target itself go up, and how clearly (z = delta / standard error)
		table = table.join(diagnostics[["delta", "z"]].rename(columns={"delta": "target_delta", "z": "target_z"}), how="left")
	return table.sort_values("effect_size")


def report(table) -> None:
	# print the numbers the failure analysis rests on
	methods = [m for m in STYLE if f"pearson_without_target_{m}" in table]
	print(f"{len(table)} perturbations held out at least once (tested {table['times_tested'].min()} to {table['times_tested'].max()} times)")
	print(f"effect size (RMS of true delta): min {table['effect_size'].min():.4f}, median {table['effect_size'].median():.4f}, max {table['effect_size'].max():.4f}")

	# Spearman's rho: rank correlation, so it measures "does one tend to rise with the other", whatever the shape
	print("\nSpearman correlation with effect size (rho, p):")
	for m in methods:
		rho, p = spearmanr(table["effect_size"], table[f"pearson_without_target_{m}"])
		print(f"  Pearson of {m:<6} vs effect size: rho = {rho:+.2f}, p = {p:.1e}")
	for m in methods:
		if m != "mean":
			rho, p = spearmanr(table["effect_size"], table[f"gain_over_mean_{m}"])
			print(f"  gain of {m:<6} over mean vs effect size: rho = {rho:+.2f}, p = {p:.1e}")

	# effect size split at the median: are weak perturbations the hard ones?
	weak = table["effect_size"] <= table["effect_size"].median()
	print("\nmean Pearson (target excluded) for weak vs strong effects (split at the median effect size):")
	for m in methods:
		col = f"pearson_without_target_{m}"
		print(f"  {m:<6} weak {table.loc[weak, col].mean():.3f}   strong {table.loc[~weak, col].mean():.3f}")

	worst_by = "mlp" if "mlp" in methods else methods[-1]
	shown = ["effect_size"] + [f"pearson_without_target_{m}" for m in methods] + [c for c in ("target_delta", "target_z") if c in table]
	print(f"\nten worst-predicted perturbations (lowest {worst_by} Pearson):")
	print(table.sort_values(f"pearson_without_target_{worst_by}")[shown].head(10).round(3).to_string())
	watched = [g for g in WATCH if g in table.index]
	if watched:
		print("\ntargets that did not go up in stage 1:")
		print(table.loc[watched, shown].round(3).to_string())


def plot(table, path, gene_set) -> None:
	# small multiples sharing the x axis (effect size), never two y scales on one plot:
	#   a = squared error, b = correlation, c = each model's gain over the mean baseline (the question being asked)
	methods = [m for m in STYLE if f"pearson_without_target_{m}" in table]
	x = table["effect_size"].to_numpy()
	fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(14, 4.4), sharex=True)
	xs = np.geomspace(x.min() * 0.9, x.max() * 1.1, 100)
	ax_a.plot(xs, xs ** 2, color="#888780", lw=1.5, ls="--", label="No change (MSE = effect size²)")
	for m in methods:
		colour, marker, label = STYLE[m]
		style = {"s": 30, "marker": marker, "color": colour, "edgecolor": "white", "linewidth": 0.8, "alpha": 0.9, "zorder": 3}
		ax_a.scatter(x, table[f"mse_without_target_{m}"], label=label, **style)
		ax_b.scatter(x, table[f"pearson_without_target_{m}"], **style)
		if m != "mean":
			ax_c.scatter(x, table[f"gain_over_mean_{m}"], **style)
	ax_a.set_xscale("log")
	ax_a.set_yscale("log")
	ax_a.set_ylabel("MSE (target excluded)")
	ax_b.set_ylabel("Pearson r (target excluded)")
	ax_c.set_ylabel("Pearson r gain over mean baseline")
	for ax in (ax_b, ax_c):
		ax.axhline(0, color="#888780", lw=0.8)
	for ax, letter in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):
		ax.set_xlabel("Effect size (RMS of true delta)")
		ax.set_title(letter, loc="left", fontweight="bold")
		ax.grid(color="#e8e6df", lw=0.6, zorder=0)
		for side in ("top", "right"):
			ax.spines[side].set_visible(False)
	# label only the perturbations worth pointing at: the ones whose target did not go up in stage 1
	for g in WATCH:
		if g in table.index:
			ax_b.annotate(g, (table.loc[g, "effect_size"], table.loc[g, "pearson_without_target_mean"]), xytext=(6, -12), textcoords="offset points", fontsize=8, color="#444441", zorder=5)
	handles, labels = ax_a.get_legend_handles_labels()
	fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9)
	fig.text(0.99, 0.01, f"{len(table)} held-out perturbations, {gene_set} gene set, target gene excluded from every metric", ha="right", fontsize=7, color="#5f5e5a")
	fig.tight_layout(rect=(0, 0.03, 1, 0.92))
	fig.savefig(path, dpi=200)
	plt.close(fig)


def main(argv=None) -> None:
	parser = argparse.ArgumentParser(description="per-perturbation failure analysis and figure")
	parser.add_argument("--stage1", default="results/stage1.npz")
	parser.add_argument("--results", default="results")
	parser.add_argument("--gene-set", choices=["provided", "controls"], default="provided")
	args = parser.parse_args(argv)
	results = Path(args.results)

	D, target, perts = load_stage1(args.stage1, args.gene_set)
	per_pert = pd.read_csv(results / f"baselines_per_perturbation_{args.gene_set}.csv")
	diag_path = results / "target_diagnostics.csv"
	diagnostics = pd.read_csv(diag_path, index_col=0) if diag_path.exists() else None

	table = per_perturbation_table(per_pert, D, target, perts, diagnostics)
	report(table)
	table.to_csv(results / f"per_perturbation_{args.gene_set}.csv")
	figure = results / f"figure_error_vs_effect_{args.gene_set}.png"
	plot(table, figure, args.gene_set)
	print(f"\nsaved {results / f'per_perturbation_{args.gene_set}.csv'} and {figure}")


if __name__ == "__main__":
	main()
