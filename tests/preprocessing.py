import numpy as np
import pandas as pd
import pertpy as pt
import scanpy as sc
import matplotlib.pyplot as plt
import scipy
import anndata

from src.data import preprocess

adata = pt.dt.norman_2019()

# check if adata.X is already preprocessed
print(adata.layers["counts"])  # all integers - these are the raw counts
print(np.asarray(adata.X[:3000].expm1().sum(axis=1)).ravel())  # all sum to 1e4 - already been log-normalised
print(adata.var["highly_variable"].value_counts().get(True))  # check number of HVGs

# take the first 5000 cells (copies only these rows) so preprocess() can be compared with the provided X
small = adata[:5000].copy()

# check that operations don't corrupt original counts
sum_before = small.layers["counts"].sum()

# create subsets to compare our log-normalised data (preprocess(), as used by the pipeline) with the preprocessed adata.X
B = small.X.copy()
A = preprocess(small).X
C = small.layers["counts"]

assert (A.indptr == B.indptr).all() and (A.indices == B.indices).all()  # check sparsity patterns are the same
assert np.allclose(A.data, B.data)  # default rtol=1e-5, atol=1e-8
print(np.count_nonzero(np.abs(A.data - B.data) > 1e-8 + 1e-5 * np.abs(B.data)))  # number of entries failing

sum_after = small.layers["counts"].sum()
assert sum_before == sum_after  # check that operations haven't corrupted original count data
