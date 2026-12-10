#!/usr/bin/env bash
# reproduces every result in this repository from the raw data, in one command:   bash reproduce.sh
# (the first run downloads Norman 2019 through pertpy; later runs use the cached copy)
set -euo pipefail

python -m pytest -q  # unit tests on synthetic data, before touching the real data
python -m src.data  # preprocessing, pseudobulk deltas, target-gene checks -> results/stage1.npz
for gene_set in provided controls; do
	python -m src.run --gene-set "$gene_set"  # baselines, MLP, sanity checks, paired comparisons
	python -m src.analysis --gene-set "$gene_set"  # per-perturbation table, failure analysis, figure
done
python -m src.report  # results/results_table.md
python -m src.doubles  # doubles vs additive baseline (extra)
