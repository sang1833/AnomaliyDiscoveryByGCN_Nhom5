from __future__ import annotations

from dataclasses import dataclass
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import DataConfig, EvalConfig, ModelConfig, TrainConfig
from .dataset import DS2GraphBatch
from .metrics import evaluate_binary_detection, grouped_reconstruction_scores
from .model import GCNAutoencoder


@dataclass(frozen=True)
class RunResult:
    metrics: dict[str, float]
    hit_rates: dict[str, float]
    topk_coverage: dict[str, float]
    loss_history: list[float]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def select_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def train_and_evaluate(
    graph_batch: DS2GraphBatch,
    *,
    data_config: DataConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    eval_config: EvalConfig,
    device: torch.device,
    seed: int,
) -> RunResult:
    set_global_seed(seed)

    model = GCNAutoencoder(
        in_dim=graph_batch.x.size(1),
        hidden_dim=model_config.hidden_dim,
        latent_dim=model_config.latent_dim,
        dropout=model_config.dropout,
        decoder_type=model_config.decoder_type,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )

    x = graph_batch.x.to(device)
    edge_index = graph_batch.edge_index.to(device)

    loss_history: list[float] = []
    start_time = time.time()
    for epoch in range(1, train_config.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        reconstruction, _ = model(x, edge_index)
        loss = F.mse_loss(reconstruction, x)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.detach().cpu()))

        if train_config.log_every > 0 and epoch % train_config.log_every == 0:
            elapsed = time.time() - start_time
            print(
                f"[{graph_batch.name}] epoch {epoch:04d}/{train_config.epochs} "
                f"loss={loss_history[-1]:.6f} elapsed={elapsed:.1f}s"
            )

    model.eval()
    with torch.no_grad():
        reconstruction, _ = model(x, edge_index)
        squared_errors = (reconstruction - x).pow(2).cpu().numpy()

    scores, _ = grouped_reconstruction_scores(squared_errors, data_config.attribute_dims)
    metrics, hit_rates, topk_coverage = evaluate_binary_detection(
        binary_labels=graph_batch.binary_labels.cpu().numpy(),
        original_labels=graph_batch.original_labels.cpu().numpy(),
        scores=scores,
        contamination=eval_config.contamination,
        top_k=eval_config.top_k,
    )
    metrics["final_train_loss"] = loss_history[-1]
    metrics["num_nodes"] = float(graph_batch.num_nodes)
    metrics["num_edges"] = float(graph_batch.num_edges)
    metrics["num_graphs"] = float(graph_batch.num_graphs)

    return RunResult(
        metrics=metrics,
        hit_rates=hit_rates,
        topk_coverage=topk_coverage,
        loss_history=loss_history,
    )
