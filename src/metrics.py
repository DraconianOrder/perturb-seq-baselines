import numpy as np
import pandas as pd


def pearson(a, b) -> float:
	# Pearson correlation. NaN when either vector is constant (e.g. the no-change prediction):
	# correlation measures how two things vary together, so it is undefined without variation
	a = np.asarray(a, dtype=np.float64)
	b = np.asarray(b, dtype=np.float64)
	if np.ptp(a) == 0 or np.ptp(b) == 0:
		return float("nan")
	a = a - a.mean()
	b = b - b.mean()
	return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def perturbation_metrics(y_true, y_pred, target, n_top=20) -> dict:
	# metrics for one perturbation, each with and without its own target gene:
	#   mse:      mean squared error over genes
	#   pearson:  correlation between true and predicted delta over genes
	#   top20:    the same correlation over the 20 most changed genes in the TRUE delta (largest |delta|)
	keep_all = np.ones(len(y_true), dtype=bool)
	keep_without = keep_all.copy()
	keep_without[target] = False
	out = {}
	for label, keep in (("with_target", keep_all), ("without_target", keep_without)):
		t = np.asarray(y_true, dtype=np.float64)[keep]
		p = np.asarray(y_pred, dtype=np.float64)[keep]
		top = np.argsort(-np.abs(t))[:n_top]
		out[f"mse_{label}"] = float(np.mean((t - p) ** 2))
		out[f"pearson_{label}"] = pearson(t, p)
		out[f"pearson_top{n_top}_{label}"] = pearson(t[top], p[top])
	return out


def bootstrap_ci(values, n_boot=2000, level=0.95, seed=0) -> tuple:
	# mean and percentile bootstrap confidence interval: resample the values with replacement many times,
	# recompute the mean each time, and take the middle 95% of those means. NaNs (undefined metrics) are dropped
	v = np.asarray(values, dtype=np.float64)
	v = v[~np.isnan(v)]
	if len(v) == 0:
		return float("nan"), float("nan"), float("nan")
	rng = np.random.default_rng(seed)
	means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
	lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
	return float(v.mean()), float(lo), float(hi)


def summarise(per_pert, metric_cols, n_boot=2000, seed=0) -> pd.DataFrame:
	# the perturbation is the unit of independence: with repeated random splits a perturbation can be in the
	# test set of several splits, so first average each perturbation over those splits, then bootstrap over
	# perturbations (each counts once)
	by_pert = per_pert.groupby(["method", "perturbation"])[metric_cols].mean()
	rows = []
	for method, table in by_pert.groupby(level="method"):
		for col in metric_cols:
			mean, lo, hi = bootstrap_ci(table[col].to_numpy(), n_boot=n_boot, seed=seed)
			rows.append({"method": method, "metric": col, "mean": mean, "ci_low": lo, "ci_high": hi, "n_perts": int(table[col].notna().sum())})
	return pd.DataFrame(rows)


def paired_difference(per_pert, method, reference, metric, n_boot=2000, seed=0) -> tuple:
	# compare two methods on the SAME perturbations: average each perturbation over its splits for both methods,
	# take the per-perturbation difference (method minus reference), then bootstrap that difference.
	# pairing removes the variation between perturbations (some are easy for every method, some hard for every
	# method), so this interval is far narrower than two separate intervals and can show a difference they hide
	table = per_pert[per_pert["method"].isin([method, reference])].groupby(["perturbation", "method"])[metric].mean().unstack()
	diff = (table[method] - table[reference]).to_numpy()
	mean, lo, hi = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
	# share of perturbations the method wins, and the share it ties exactly (e.g. an MLP whose best epoch was 0 for every
	# seed predicts exactly the mean baseline); ties are neither wins nor losses
	tie = np.abs(diff) < 1e-12
	win = (diff < 0) if metric.startswith("mse") else (diff > 0)
	return mean, lo, hi, float(np.mean(win & ~tie)), float(np.mean(tie))
