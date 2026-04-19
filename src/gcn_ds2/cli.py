from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import apply_cli_overrides, load_config
from .dataset import list_graph_files, load_graph_batch
from .train import select_device, train_and_evaluate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the DS2 GCN-only anomaly detection pipeline.")
    parser.add_argument("--config", default="configs/ds2_gcn.toml", help="Path to a TOML config file.")
    parser.add_argument("--graph-dir", help="Override graph directory.")
    parser.add_argument("--output-dir", help="Override output directory.")
    parser.add_argument("--epochs", type=int, help="Override training epochs.")
    parser.add_argument("--seed", type=int, help="Override base random seed.")
    parser.add_argument("--device", help="Override device: auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--limit", type=int, help="Only run the first N DS2 graph files.")
    parser.add_argument("--decoder", choices=["mlp", "gcn"], help="Choose decoder type.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config = load_config(args.config)
    config = apply_cli_overrides(
        config,
        graph_dir=args.graph_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
        limit=args.limit,
        decoder=args.decoder,
    )

    device = select_device(config.run.device)
    graph_files = list_graph_files(config.run.graph_dir, config.run.limit)
    if not graph_files:
        raise FileNotFoundError(f"No graph files found in {config.run.graph_dir}.")

    output_dir = config.run.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_rows: list[dict[str, float | str]] = []
    hit_rate_rows: list[dict[str, float | str]] = []
    topk_rows: list[dict[str, float | str]] = []

    print(f"Using device: {device}")
    print(f"Decoder type: {config.model.decoder_type}")
    print(f"Graph files: {len(graph_files)}")

    for index, graph_path in enumerate(graph_files):
        run_seed = config.run.seed + index
        graph_batch = load_graph_batch(graph_path, config.data)
        print(
            f"[{graph_batch.name}] nodes={graph_batch.num_nodes} "
            f"edges={graph_batch.num_edges} graphs={graph_batch.num_graphs} seed={run_seed}"
        )

        result = train_and_evaluate(
            graph_batch,
            data_config=config.data,
            model_config=config.model,
            train_config=config.train,
            eval_config=config.eval,
            device=device,
            seed=run_seed,
        )

        metrics_row: dict[str, float | str] = {
            "file": graph_batch.name,
            "decoder_type": config.model.decoder_type,
            **result.metrics,
        }
        hit_rate_row: dict[str, float | str] = {"file": graph_batch.name, **result.hit_rates}
        topk_row: dict[str, float | str] = {"file": graph_batch.name, **result.topk_coverage}
        metrics_rows.append(metrics_row)
        hit_rate_rows.append(hit_rate_row)
        topk_rows.append(topk_row)

    metrics_df = pd.DataFrame(metrics_rows)
    hit_rate_df = pd.DataFrame(hit_rate_rows)
    topk_df = pd.DataFrame(topk_rows)

    metrics_path = output_dir / "ds2_metrics.csv"
    hit_rate_path = output_dir / "ds2_hit_rates.csv"
    topk_path = output_dir / "ds2_topk_coverage.csv"
    summary_path = output_dir / "ds2_summary.json"

    metrics_df.to_csv(metrics_path, index=False)
    hit_rate_df.to_csv(hit_rate_path, index=False)
    topk_df.to_csv(topk_path, index=False)

    numeric_metrics = metrics_df.drop(columns=["file", "decoder_type"], errors="ignore")
    summary = {
        "device": str(device),
        "decoder_type": config.model.decoder_type,
        "graph_dir": str(config.run.graph_dir),
        "output_dir": str(output_dir),
        "num_files": len(graph_files),
        "metrics_mean": numeric_metrics.mean(numeric_only=True).to_dict(),
        "metrics_std": numeric_metrics.std(numeric_only=True).to_dict(),
        "hit_rates_mean": hit_rate_df.drop(columns=["file"], errors="ignore").mean(numeric_only=True).to_dict(),
        "topk_coverage_mean": topk_df.drop(columns=["file"], errors="ignore").mean(numeric_only=True).to_dict(),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("")
    print("Metric summary")
    print(metrics_df.to_string(index=False))
    print("")
    print("Saved:")
    print(f"  {metrics_path}")
    print(f"  {hit_rate_path}")
    print(f"  {topk_path}")
    print(f"  {summary_path}")
