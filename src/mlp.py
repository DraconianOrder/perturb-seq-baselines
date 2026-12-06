import numpy as np
import torch
from torch import nn

from src.models import gene_embedding


# the MLP is the low-rank linear model with W replaced by a small nonlinear network f:
#   linear:  delta(p) = b + G W g_p
#   MLP:     delta(p) = b + G f(g_p),   f: k numbers -> 2 hidden layers of 64 with ReLU -> k numbers
# same input (the target gene's embedding), same output space (the k gene patterns), so the only thing that
# changes is that the map from embedding to effect can bend. if f were a single linear layer it would be the
# linear model again


class TargetMLP(nn.Module):
	def __init__(self, k, hidden=64):
		super().__init__()
		self.net = nn.Sequential(
			nn.Linear(k, hidden), nn.ReLU(),  # layer 1: mix the k inputs, then bend (ReLU keeps positives, zeroes negatives)
			nn.Linear(hidden, hidden), nn.ReLU(),  # layer 2
			nn.Linear(hidden, k),  # back to k coefficients, one per gene pattern
		)
		# start the last layer at zero: before any training f(g_p) = 0, so the prediction is exactly b, the mean
		# baseline. training only moves away from the mean if that lowers the loss
		nn.init.zeros_(self.net[-1].weight)
		nn.init.zeros_(self.net[-1].bias)

	def forward(self, x):
		return self.net(x)


def make_inputs(G, targets, mu=None, sd=None) -> tuple:
	# each perturbation's input is its target gene's row of G, standardised (mean 0, sd 1 per coordinate, using
	# the fitting perturbations' statistics) so that no coordinate dominates just because its scale is larger
	x = G[targets]
	if mu is None:
		mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-8
	return (x - mu) / sd, mu, sd


def train_net(G, b, x, Y, epochs, seed, x_val=None, Y_val=None, hidden=64, lr=1e-3, weight_decay=1e-2, patience=200) -> tuple:
	# full-batch training (all fitting perturbations every step) of f with AdamW, loss = mean squared error in gene space.
	# with a validation set: evaluate after every epoch, remember the epoch with the lowest validation loss, and stop
	# once it has not improved for `patience` epochs (early stopping). returns the trained net and that best epoch
	torch.manual_seed(seed)
	net = TargetMLP(G.shape[1], hidden)
	opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)  # weight decay pulls weights towards 0, i.e. towards the mean baseline
	Gt, bt = torch.tensor(G, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)
	X, Yt = torch.tensor(x, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
	predict = lambda inputs: bt + net(inputs) @ Gt.T  # b + G f(g_p) for every row at once
	track = x_val is not None
	if track:
		Xv, Yv = torch.tensor(x_val, dtype=torch.float32), torch.tensor(Y_val, dtype=torch.float32)
		with torch.no_grad():
			best_loss, best_epoch = ((predict(Xv) - Yv) ** 2).mean().item(), 0  # epoch 0 = the mean baseline
	for epoch in range(1, epochs + 1):
		opt.zero_grad()
		loss = ((predict(X) - Yt) ** 2).mean()
		loss.backward()  # gradients of the loss with respect to every weight
		opt.step()  # move each weight a small step downhill
		if track:
			with torch.no_grad():
				val_loss = ((predict(Xv) - Yv) ** 2).mean().item()
			if val_loss < best_loss:
				best_loss, best_epoch = val_loss, epoch
			elif epoch - best_epoch >= patience:
				break
	return net, (best_epoch if track else epochs)


def fit_mlp(D_train, t_train, D_val, t_val, k=10, max_epochs=3000, seeds=(0, 1, 2, 3, 4), **kwargs) -> dict:
	# two phases per seed:
	#   1. fit the embedding on train only, train on train, early-stop on val -> the best number of epochs
	#   2. refit the embedding on train + val, retrain from scratch on train + val for that many epochs
	# phase 2 means the MLP finally uses the same 84 perturbations as the baselines, so the comparison is fair.
	# the seeds' predictions are averaged (an ensemble), which smooths out the randomness of each training run
	D_train, D_val = np.asarray(D_train, dtype=np.float64), np.asarray(D_val, dtype=np.float64)
	b1, G1 = gene_embedding(D_train, k)
	x1, mu1, sd1 = make_inputs(G1, t_train)
	xv, _, _ = make_inputs(G1, t_val, mu1, sd1)
	D_fit, t_fit = np.vstack([D_train, D_val]), np.concatenate([t_train, t_val])
	b2, G2 = gene_embedding(D_fit, k)
	x2, mu2, sd2 = make_inputs(G2, t_fit)
	nets, best_epochs = [], []
	for seed in seeds:
		_, best = train_net(G1, b1, x1, D_train, max_epochs, seed, xv, D_val, **kwargs)
		net, _ = train_net(G2, b2, x2, D_fit, best, seed, **kwargs)
		nets.append(net)
		best_epochs.append(best)
	return {"nets": nets, "G": G2, "b": b2, "mu": mu2, "sd": sd2, "best_epochs": best_epochs}


def predict_mlp(model, targets) -> np.ndarray:
	x, _, _ = make_inputs(model["G"], targets, model["mu"], model["sd"])
	X = torch.tensor(x, dtype=torch.float32)
	with torch.no_grad():
		coefs = np.mean([net(X).numpy() for net in model["nets"]], axis=0)  # average the seeds
	return model["b"] + coefs @ model["G"].T
