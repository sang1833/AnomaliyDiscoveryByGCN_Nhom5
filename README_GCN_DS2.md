# GCN-only DS2 Pipeline

This package is a clean DS2-only rewrite of the original repository's GCN experiment.
It targets Python 3.14.4 and keeps only the graph-based anomaly detection path.

## Scope

- dataset: DS2 only
- model: full-batch GCN autoencoder
- decoder variants: `mlp` and `gcn`
- task: binary anomaly detection with per-type analysis
- inputs: existing `process_graphs/ds2/*.sav` artifacts

## Design choices

- no TensorFlow or Keras
- no notebook dependency
- no `NeighborLoader`
- no attempt to reproduce the paper's exact metrics
- evaluation uses explicit top-k and contamination-based thresholds

## Install

Use Python 3.14.4, then install PyTorch and PyTorch Geometric from their official instructions first:

- https://pytorch.org/get-started/locally/
- https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

Then install this package in editable mode:

```powershell
pip install -e .
```

## Run

```powershell
python -m gcn_ds2 --config configs/ds2_gcn.toml
```

Run the graph-aware decoder variant:

```powershell
python -m gcn_ds2 --config configs/ds2_gcn.toml --decoder gcn
```
