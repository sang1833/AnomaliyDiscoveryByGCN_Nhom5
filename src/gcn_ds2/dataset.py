from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle

import torch
from torch_geometric.data import Batch

from .config import DataConfig


@dataclass(frozen=True)
class DS2GraphBatch:
    name: str
    path: Path
    x: torch.Tensor
    edge_index: torch.Tensor
    binary_labels: torch.Tensor
    original_labels: torch.Tensor
    num_graphs: int
    num_nodes: int
    num_edges: int


def list_graph_files(graph_dir: str | Path, limit: int = 0) -> list[Path]:
    directory = Path(graph_dir)
    files = sorted(path for path in directory.glob("*.sav") if path.is_file())
    if limit > 0:
        return files[:limit]
    return files


def load_graph_batch(path: str | Path, data_config: DataConfig) -> DS2GraphBatch:
    graph_path = Path(path)
    with graph_path.open("rb") as handle:
        graph_list = pickle.load(handle)

    batch = Batch.from_data_list(graph_list)
    raw_x = batch.x.detach().clone().float()

    original_labels = raw_x[:, -1].long()
    binary_labels = (original_labels > 0).long()

    feature_start = 1 if data_config.drop_first_feature else 0
    feature_end = -1 if data_config.drop_last_feature else raw_x.size(1)
    if feature_end == -1:
        features = raw_x[:, feature_start:-1]
    else:
        features = raw_x[:, feature_start:feature_end]

    if data_config.attribute_dims:
        expected_dim = sum(data_config.attribute_dims)
        if features.size(1) != expected_dim:
            raise ValueError(
                f"{graph_path.name} has {features.size(1)} features but "
                f"attribute_dims expects {expected_dim}."
            )

    if data_config.standardize:
        features = standardize_columns(features)

    return DS2GraphBatch(
        name=graph_path.stem,
        path=graph_path,
        x=features,
        edge_index=batch.edge_index.long(),
        binary_labels=binary_labels,
        original_labels=original_labels,
        num_graphs=len(graph_list),
        num_nodes=features.size(0),
        num_edges=batch.edge_index.size(1),
    )


def standardize_columns(features: torch.Tensor) -> torch.Tensor:
    mean = features.mean(dim=0, keepdim=True)
    std = features.std(dim=0, keepdim=True)
    std = torch.where(std < 1e-12, torch.ones_like(std), std)
    return (features - mean) / std
