import argparse
from pathlib import Path

import pandas as pd

# writes results/results_table.md from the CSVs that src/run.py saves, so the README's numbers always come from the
# latest run instead of being copied by hand

METHODS = [("no_change", "No change"), ("mean", "Mean baseline"), ("linear", "Low-rank linear"), ("mlp", "MLP"), ("linear_shuffled", "Linear, shuffled targets"), ("mlp_shuffled", "MLP, shuffled targets")]
METRICS = [("pearson_without_target", "Pearson r"), ("pearson_top20_without_target", "Pearson r, top 20 genes"), ("mse_without_target", "MSE")]


def fmt(value, lo, hi, metric) -> str:
	if pd.isna(value):
		return "n/a"
	f = ".2e" if metric.startswith("mse") else ".3f"
	return f"{value:{f}} [{lo:{f}}, {hi:{f}}]"


def tables(results, gene_set) -> str:
	summary = pd.read_csv(results / f"baselines_summary_{gene_set}.csv").set_index(["method", "metric"])
	paired = pd.read_csv(results / f"baselines_paired_{gene_set}.csv").set_index(["method", "metric"])
	n = int(summary.loc[("mean", "pearson_without_target"), "n_perts"])
	lines = [f"### {gene_set.capitalize()} gene set ({n} held-out perturbations)", "", "Mean over held-out perturbations [95% bootstrap CI], target gene excluded:", ""]
	lines += ["| Method | " + " | ".join(name for _, name in METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
	for method, name in METHODS:
		if (method, "mse_without_target") in summary.index:
			cells = [fmt(*summary.loc[(method, m), ["mean", "ci_low", "ci_high"]], m) for m, _ in METRICS]
			lines.append(f"| {name} | " + " | ".join(cells) + " |")
	lines += ["", "Paired difference from the mean baseline [95% bootstrap CI] (positive Pearson / negative MSE = better than the mean):", ""]
	lines += ["| Method | " + " | ".join(name for _, name in METRICS) + " | Better / tied (Pearson r) |", "|---" * (len(METRICS) + 2) + "|"]
	for method, name in METHODS:
		if (method, "pearson_without_target") in paired.index:
			cells = [fmt(*paired.loc[(method, m), ["diff", "ci_low", "ci_high"]], m) for m, _ in METRICS]
			row = paired.loc[(method, "pearson_without_target")]
			tied = f"{row['share_tied']:.0%}" if "share_tied" in row else "n/a"  # older runs did not record ties
			lines.append(f"| {name} | " + " | ".join(cells) + f" | {row['share_better']:.0%} / {tied} |")
	return "\n".join(lines)


def main(argv=None) -> None:
	parser = argparse.ArgumentParser(description="write the results tables as markdown")
	parser.add_argument("--results", default="results")
	args = parser.parse_args(argv)
	results = Path(args.results)
	parts = [tables(results, gs) for gs in ("provided", "controls") if (results / f"baselines_summary_{gs}.csv").exists()]
	text = "## Results\n\n" + "\n\n".join(parts) + "\n"
	(results / "results_table.md").write_text(text)
	print(text)
	print(f"saved {results / 'results_table.md'}")


if __name__ == "__main__":
	main()
