import json

import numpy as np


def gene_splits(n_perts, n_splits=5, val_frac=0.2, seed=0) -> list:
	# k-fold cross-validation over whole perturbations, never cells: shuffle the perturbations once and cut them into
	# n_splits folds, so every perturbation is in the test set of exactly one split (with independent random splits
	# about a third would never be tested and others would be tested several times).
	# within each split the rest is divided into train and val; val is an inner split used only by the MLP (stage 3) to
	# decide when to stop training, and the baselines fit on train + val. split i draws its val from seed + 1 + i, and
	# stores seed + i (used for the shuffled-target checks), so every split can be rebuilt exactly
	order = np.random.default_rng(seed).permutation(n_perts)
	folds = np.array_split(order, n_splits)
	splits = []
	for i in range(n_splits):
		test = folds[i]
		rest = np.random.default_rng(seed + 1 + i).permutation(np.concatenate(folds[:i] + folds[i + 1:]))
		n_val = int(round(val_frac * len(rest)))
		splits.append({"seed": seed + i, "test": np.sort(test), "val": np.sort(rest[:n_val]), "train": np.sort(rest[n_val:])})
	return splits


def save_splits(splits, perts, path) -> None:
	# saved by perturbation name, so the file is readable and does not depend on the order of the perturbations
	out = []
	for s in splits:
		out.append({"seed": s["seed"], **{part: [str(perts[i]) for i in s[part]] for part in ("train", "val", "test")}})
	with open(path, "w") as f:
		json.dump(out, f, indent=1)
