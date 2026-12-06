import json

import numpy as np


def gene_splits(n_perts, n_splits=5, test_frac=0.2, val_frac=0.2, seed=0) -> list:
	# repeated random splits of whole perturbations, never of cells: within a split every perturbation is in
	# exactly one of train / val / test. val is an inner split used only by the MLP (stage 3) to decide when to
	# stop training; the baselines fit on train + val. split i uses seed + i, so each split can be rebuilt exactly
	splits = []
	for i in range(n_splits):
		rng = np.random.default_rng(seed + i)
		order = rng.permutation(n_perts)
		n_test = int(round(test_frac * n_perts))
		n_val = int(round(val_frac * (n_perts - n_test)))
		splits.append({
			"seed": seed + i,
			"test": np.sort(order[:n_test]),
			"val": np.sort(order[n_test:n_test + n_val]),
			"train": np.sort(order[n_test + n_val:]),
		})
	return splits


def save_splits(splits, perts, path) -> None:
	# saved by perturbation name, so the file is readable and does not depend on the order of the perturbations
	out = []
	for s in splits:
		out.append({"seed": s["seed"], **{part: [str(perts[i]) for i in s[part]] for part in ("train", "val", "test")}})
	with open(path, "w") as f:
		json.dump(out, f, indent=1)
