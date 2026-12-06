# manually finding and counting the perturbation singles and doubles

import numpy as np
import pandas as pd
import pertpy as pt
import scanpy as sc
import matplotlib.pyplot as plt
import scipy
import anndata

from src.data import check_guide_columns

adata = pt.dt.norman_2019()

# counting unique singles and cells per single
# found 105 singles
data_copy = adata.obs.copy().filter(regex=("guide.*"))
data_copy = data_copy.copy().drop(["guide_identity", "guide_ids"], axis=1)
s = (data_copy.sum(axis=1) == 1)
print(s)
r = adata.obs["perturbation_name"][s].value_counts()
print(r)
r = r[r != 0]
print(r)
print(r.median())
print(r.min())
print(r.max())

# finding doubles - found 131 by two different methods
data_copy = adata.obs.copy().filter(regex=("guide.*"))
data_copy = data_copy.copy().drop(["guide_identity", "guide_ids"], axis=1)
print(data_copy)
print(data_copy.columns)
print(data_copy.dtypes)
print(data_copy.nunique(axis=0))
print(data_copy.nunique(axis=1))
t = data_copy.sum(axis=1)
print(t)
s = (data_copy.sum(axis=1) == 2)
r = adata.obs["perturbation_name"][s].value_counts()
print((r > 0).value_counts().get(True))
print(t.value_counts())
print(t.value_counts().get(float(2), 0))
print(adata.obs["perturbation_name"].value_counts())
print(adata.obs["perturbation_name"].value_counts().get("control", 0))

# confirm cell by cell that the guide indicator columns agree with perturbation_name:
# values only 0/1, 0 active guides <=> control, 1 <=> single (its own gene), 2 <=> double
check_guide_columns(adata)
print("guide columns agree with perturbation_name")
