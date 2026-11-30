import numpy as np
import pandas as pd
import pertpy as pt
import scanpy as sc
import matplotlib.pyplot as plt
import scipy
import anndata

adata = pt.dt.norman_2019()

# check if adata.X is already preprocessed
print(adata.layers["counts"])  # all integers - these are the raw counts
print(np.asarray(adata.X[:3000].expm1().sum(axis=1)).ravel())  # all sum to 1e4 - already been log-normalised
print(adata.var["highly_variable"].value_counts().get(True))  # check number of HVGs

# check that operations don't corrupt original counts
sum_before = adata.layers["counts"].sum()

# log-normalise manually from raw counts
data_copy_hand = adata.layers["counts"].copy()[:5000].astype(np.float64)
data_copy_hand.data = (1e4 * data_copy_hand.data / np.repeat(data_copy_hand.sum(axis=1), np.diff(data_copy_hand.indptr))[0]).A.ravel()
data_copy_hand = data_copy_hand.log1p()

# create subsets to compare manually log-normalised data with the preprocessed adata.X
B = adata.X[:5000]
A = data_copy_hand
C = adata.layers["counts"][:5000]

assert (A.indptr == B.indptr).all() and (A.indices == B.indices).all()  # check sparsity patterns are the same
print(np.allclose(A.data, B.data))  # default rtol=1e-5, atol=1e-8
print(np.count_nonzero(np.abs(A.data - B.data) > 1e-8 + 1e-5 * np.abs(B.data)))  # number of entries failing

sum_after = adata.layers["counts"].sum()
assert sum_before == sum_after  # check that operations haven't corrupted original count data
