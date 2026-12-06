import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import metrics, mlp, models
from src.splits import gene_splits, save_splits

KEY_METRICS = ["pearson_without_target", "pearson_top20_without_target", "mse_without_target", "pearson_with_target"]


def load_stage1(path="results/stage1.npz", gene_set="provided") -> tuple:
	# deltas restricted to the chosen gene set, with each target's position recomputed inside that set
	npz = np.load(path)
	keep = npz["genes_provided"] if gene_set == "provided" else npz["genes_controls"]
	D = npz["deltas"][:, keep]
	target = np.searchsorted(keep, npz["target_pos"])  # keep is sorted, so this finds each target's new column
	assert (keep[target] == npz["target_pos"]).all(), "a target gene is missing from the gene set"
	return D, target, [str(p) for p in npz["perturbations"]]


def predict_split(D, target, split, method, shuffle_seed=None, log=None) -> np.ndarray:
	# fit on the non-test perturbations (train + val), then predict the test perturbations from their targets only
	fit_idx = np.concatenate([split["train"], split["val"]])
	fit_targets = target[fit_idx]
	if shuffle_seed is not None:
		# sanity check: break the link between each training perturbation and its target gene
		fit_targets = np.random.default_rng(shuffle_seed).permutation(fit_targets)
	if method == "mlp":
		# the MLP needs train and val separately (val decides when to stop training, see src/mlp.py)
		n_train = len(split["train"])
		model = mlp.fit_mlp(D[split["train"]], fit_targets[:n_train], D[split["val"]], fit_targets[n_train:])
		if log is not None:
			log.append(model["best_epochs"])
		return mlp.predict_mlp(model, target[split["test"]])
	fit, predict = models.METHODS[method]
	model = fit(D[fit_idx], fit_targets)
	return predict(model, target[split["test"]])


def evaluate(D, target, perts, splits, include_mlp=True) -> pd.DataFrame:
	# one row per (split, test perturbation, method) with every metric
	rows = []
	for s, split in enumerate(splits):
		test = split["test"]
		preds = {method: predict_split(D, target, split, method) for method in models.METHODS}
		preds["linear_shuffled"] = predict_split(D, target, split, "linear", shuffle_seed=split["seed"])
		if include_mlp:
			epochs, epochs_shuffled = [], []
			preds["mlp"] = predict_split(D, target, split, "mlp", log=epochs)
			preds["mlp_shuffled"] = predict_split(D, target, split, "mlp", shuffle_seed=split["seed"], log=epochs_shuffled)
			# epoch 0 = early stopping kept the starting point, which is exactly the mean baseline
			print(f"  split {s}: MLP best epochs per seed {epochs[0]}, shuffled {epochs_shuffled[0]}")
		preds["truth"] = D[test]  # sanity check: the truth scored against itself must be perfect
		for method, P in preds.items():
			for row, i in enumerate(test):
				rows.append({"split": s, "perturbation": perts[i], "method": method, **metrics.perturbation_metrics(D[i], P[row], target[i])})
	return pd.DataFrame(rows)


def main(argv=None) -> None:
	parser = argparse.ArgumentParser(description="baselines and MLP on held-out single-gene perturbations")
	parser.add_argument("--stage1", default="results/stage1.npz")
	parser.add_argument("--gene-set", choices=["provided", "controls"], default="provided")
	parser.add_argument("--n-splits", type=int, default=5)
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--out", default="results")
	parser.add_argument("--no-mlp", action="store_true", help="baselines only (fast)")
	args = parser.parse_args(argv)
	out = Path(args.out)
	out.mkdir(parents=True, exist_ok=True)

	D, target, perts = load_stage1(args.stage1, args.gene_set)
	splits = gene_splits(len(perts), n_splits=args.n_splits, seed=args.seed)
	save_splits(splits, perts, out / f"splits_{args.gene_set}.json")
	sizes = f"{len(splits[0]['train'])} train / {len(splits[0]['val'])} val / {len(splits[0]['test'])} test"
	print(f"{len(perts)} perturbations x {D.shape[1]} genes ({args.gene_set} gene set); {args.n_splits} splits of {sizes}")

	per_pert = evaluate(D, target, perts, splits, include_mlp=not args.no_mlp)
	metric_cols = [c for c in per_pert.columns if c not in ("split", "perturbation", "method")]
	summary = metrics.summarise(per_pert, metric_cols, seed=args.seed)
	per_pert.to_csv(out / f"baselines_per_perturbation_{args.gene_set}.csv", index=False)
	summary.to_csv(out / f"baselines_summary_{args.gene_set}.csv", index=False)

	# sanity check 1: truth vs itself
	truth = per_pert[per_pert["method"] == "truth"]
	assert np.allclose(truth["mse_without_target"], 0) and np.allclose(truth["pearson_without_target"], 1)
	print("[ok] truth vs itself: MSE 0, Pearson 1")

	# results table: mean [95% CI] over perturbations
	shown = summary[summary["metric"].isin(KEY_METRICS)].copy()
	fmt = lambda r: ".2e" if r["metric"].startswith("mse") else ".3f"  # MSEs are tiny (most genes barely change)
	shown["value"] = shown.apply(lambda r: f"{r['mean']:{fmt(r)}} [{r['ci_low']:{fmt(r)}}, {r['ci_high']:{fmt(r)}}]", axis=1)
	order = [m for m in ["no_change", "mean", "linear", "linear_shuffled", "mlp", "mlp_shuffled"] if m in set(shown["method"])]
	table = shown.pivot(index="method", columns="metric", values="value").reindex(order)[KEY_METRICS]
	print("\nmean [95% bootstrap CI] over held-out perturbations (no_change has no Pearson: its prediction is constant)")
	print(table.to_string())

	# sanity check 2: with shuffled targets the linear model should do no better than the mean baseline
	s = summary.set_index(["method", "metric"])["mean"]
	linear, shuffled, mean = (s[(m, "pearson_without_target")] for m in ("linear", "linear_shuffled", "mean"))
	print(f"\nshuffled-target check (pearson_without_target): linear {linear:.3f}, shuffled {shuffled:.3f}, mean baseline {mean:.3f}")
	# paired comparison against the mean baseline (the one to beat): per-perturbation differences, bootstrapped
	print("\npaired difference vs the mean baseline, mean [95% CI]; better than mean = positive for Pearson, negative for MSE")
	paired = []
	for method in [m for m in ("linear", "linear_shuffled", "mlp", "mlp_shuffled") if m in set(per_pert["method"])]:
		for metric in ("pearson_without_target", "pearson_top20_without_target", "mse_without_target"):
			d, lo, hi, better, tied = metrics.paired_difference(per_pert, method, "mean", metric, seed=args.seed)
			paired.append({"method": method, "reference": "mean", "metric": metric, "diff": d, "ci_low": lo, "ci_high": hi, "share_better": better, "share_tied": tied})
			f = ".2e" if metric.startswith("mse") else ".3f"
			print(f"  {method:<16} {metric:<30} {d:+{f}} [{lo:+{f}}, {hi:+{f}}]   better on {better:.0%}, tied on {tied:.0%} of perturbations")
	pd.DataFrame(paired).to_csv(out / f"baselines_paired_{args.gene_set}.csv", index=False)

	print(f"\nsaved results to {out}/")


if __name__ == "__main__":
	main()
