from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class RunConfig:
    graph_dir: Path
    output_dir: Path
    seed: int = 7
    device: str = "auto"
    limit: int = 0


@dataclass(frozen=True)
class DataConfig:
    drop_first_feature: bool = True
    drop_last_feature: bool = True
    standardize: bool = True
    attribute_dims: tuple[int, ...] = ()


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int = 64
    latent_dim: int = 32
    dropout: float = 0.2
    decoder_type: str = "mlp"


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 150
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    log_every: int = 25


@dataclass(frozen=True)
class EvalConfig:
    contamination: float = 0.10
    top_k: int = 10


@dataclass(frozen=True)
class AppConfig:
    run: RunConfig
    data: DataConfig
    model: ModelConfig
    train: TrainConfig
    eval: EvalConfig


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)

    run = raw.get("run", {})
    data = raw.get("data", {})
    model = raw.get("model", {})
    train = raw.get("train", {})
    evaluation = raw.get("eval", {})

    return AppConfig(
        run=RunConfig(
            graph_dir=Path(run.get("graph_dir", "process_graphs/ds2")),
            output_dir=Path(run.get("output_dir", "results/gcn_ds2")),
            seed=int(run.get("seed", 7)),
            device=str(run.get("device", "auto")),
            limit=int(run.get("limit", 0)),
        ),
        data=DataConfig(
            drop_first_feature=bool(data.get("drop_first_feature", True)),
            drop_last_feature=bool(data.get("drop_last_feature", True)),
            standardize=bool(data.get("standardize", True)),
            attribute_dims=tuple(int(value) for value in data.get("attribute_dims", [])),
        ),
        model=ModelConfig(
            hidden_dim=int(model.get("hidden_dim", 64)),
            latent_dim=int(model.get("latent_dim", 32)),
            dropout=float(model.get("dropout", 0.2)),
            decoder_type=str(model.get("decoder_type", "mlp")).lower(),
        ),
        train=TrainConfig(
            epochs=int(train.get("epochs", 150)),
            learning_rate=float(train.get("learning_rate", 1e-3)),
            weight_decay=float(train.get("weight_decay", 1e-5)),
            log_every=int(train.get("log_every", 25)),
        ),
        eval=EvalConfig(
            contamination=float(evaluation.get("contamination", 0.10)),
            top_k=int(evaluation.get("top_k", 10)),
        ),
    )


def apply_cli_overrides(
    config: AppConfig,
    *,
    graph_dir: str | None = None,
    output_dir: str | None = None,
    epochs: int | None = None,
    seed: int | None = None,
    device: str | None = None,
    limit: int | None = None,
    decoder: str | None = None,
) -> AppConfig:
    run = config.run
    train = config.train
    model = config.model

    if graph_dir is not None:
        run = replace(run, graph_dir=Path(graph_dir))
    if output_dir is not None:
        run = replace(run, output_dir=Path(output_dir))
    if seed is not None:
        run = replace(run, seed=seed)
    if device is not None:
        run = replace(run, device=device)
    if limit is not None:
        run = replace(run, limit=limit)
    if epochs is not None:
        train = replace(train, epochs=epochs)
    if decoder is not None:
        model = replace(model, decoder_type=decoder.lower())

    return replace(config, run=run, train=train, model=model)
