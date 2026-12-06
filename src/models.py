import numpy as np


# every model has the same two steps:
#   fit(D, targets)            D: deltas of the non-test perturbations (perturbations x genes),
#                              targets: column position of each one's target gene
#   predict(model, targets)    deltas for new perturbations, given only their target genes


def fit_no_change(D, targets) -> dict:
	# baseline 1: nothing changes (the zero vector in delta space)
	return {"n_genes": D.shape[1]}


def predict_no_change(model, targets) -> np.ndarray:
	return np.zeros((len(targets), model["n_genes"]))


def fit_mean(D, targets) -> dict:
	# baseline 2: the average effect of the training perturbations, whatever the target
	return {"b": np.asarray(D, dtype=np.float64).mean(axis=0)}


def predict_mean(model, targets) -> np.ndarray:
	return np.tile(model["b"], (len(targets), 1))


def gene_embedding(D, k) -> tuple:
	# PCA embedding of every read-out gene, built from the training perturbations only.
	# centre each gene's deltas across the training perturbations; the top k principal axes then give each gene
	# k coordinates (how it moves along the main patterns of response). a held-out perturbation's target is
	# also a read-out gene, so it has an embedding although that perturbation was never seen in training
	D = np.asarray(D, dtype=np.float64)
	b = D.mean(axis=0)
	Yc = (D - b).T  # genes x training perturbations, centred
	U, S, Vt = np.linalg.svd(Yc, full_matrices=False)
	k = min(k, len(S))
	G = U[:, :k] * S[:k]  # genes x k: each gene's coordinates on the top k axes
	return b, G


def fit_linear(D, targets, k=10, ridge=0.1) -> dict:
	# baseline 3: low-rank linear model   delta(p) = b + G W g_p
	#   G (genes x k): gene embedding; g_p = G[target of p]: the perturbation's embedding; W (k x k): weights.
	# least squares with a small ridge term on both sides:  W = (G'G + rI)^-1 G' Yc P (P'P + rI)^-1
	b, G = gene_embedding(D, k)
	P = G[targets]  # training perturbations x k
	Yc = (np.asarray(D, dtype=np.float64) - b).T  # genes x training perturbations
	I = np.eye(G.shape[1])
	left = np.linalg.solve(G.T @ G + ridge * I, G.T @ Yc @ P)  # k x k
	W = np.linalg.solve(P.T @ P + ridge * I, left.T).T  # left @ (P'P + rI)^-1, using that P'P + rI is symmetric
	return {"b": b, "G": G, "W": W}


def predict_linear(model, targets) -> np.ndarray:
	P = model["G"][targets]  # embeddings of the perturbations to predict, from their target genes
	return model["b"] + P @ model["W"].T @ model["G"].T  # perturbations x genes


METHODS = {
	"no_change": (fit_no_change, predict_no_change),
	"mean": (fit_mean, predict_mean),
	"linear": (fit_linear, predict_linear),
}
