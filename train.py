from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import MetaPopulationGraph
from dynamics import SimulationConfig, build_dataset
from model import MetaThresholdGNN
from threshold import infer_thresholds


@dataclass
class TrainingConfig:
    hidden_dim: int = 64
    num_layers: int = 3
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 40
    train_fraction: float = 0.8
    seed: int = 42
    node_loss_weight: float = 1.0
    global_loss_weight: float = 0.25
    candidate_loss_weight: float = 0.35


def split_dataset(num_items: int, train_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    indices = np.arange(num_items)
    rng.shuffle(indices)
    split = max(1, int(round(num_items * train_fraction)))
    split = min(split, num_items - 1) if num_items > 1 else 1
    return indices[:split].tolist(), indices[split:].tolist()


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return 0.0
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    if denom <= 1e-12:
        return 0.0
    numer = float(np.sum((y_true - y_pred) ** 2))
    return 1.0 - numer / denom


def _safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2:
        return 0.0
    true_std = float(y_true.std())
    pred_std = float(y_pred.std())
    if true_std <= 1e-12 or pred_std <= 1e-12:
        return 0.0
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def compare_thresholds(
    model: MetaThresholdGNN,
    dataset: list[MetaPopulationGraph],
    indices: list[int],
    split_name: str = "test",
) -> dict[str, object]:
    if not indices:
        return {
            "global_mae": 0.0,
            "global_rmse": 0.0,
            "global_r2": 0.0,
            "global_pearson": 0.0,
            "records": [],
        }

    model.eval()
    true_values = []
    pred_values = []
    records = []
    with torch.no_grad():
        for idx in indices:
            sample = dataset[idx]
            pred = model(sample)
            true_threshold = float(sample.global_threshold)
            pred_threshold = float(pred["global_threshold"].item())
            true_values.append(true_threshold)
            pred_values.append(pred_threshold)
            records.append(
                {
                    "graph_index": int(idx),
                    "split": split_name,
                    "true_global_threshold": true_threshold,
                    "pred_global_threshold": pred_threshold,
                    "abs_error": abs(pred_threshold - true_threshold),
                    "num_nodes": int(sample.num_nodes),
                }
            )

    true_arr = np.asarray(true_values, dtype=np.float64)
    pred_arr = np.asarray(pred_values, dtype=np.float64)
    abs_err = np.abs(pred_arr - true_arr)
    sq_err = (pred_arr - true_arr) ** 2
    return {
        "global_mae": float(abs_err.mean()),
        "global_rmse": float(np.sqrt(sq_err.mean())),
        "global_r2": _safe_r2(true_arr, pred_arr),
        "global_pearson": _safe_pearson(true_arr, pred_arr),
        "records": records,
    }


def evaluate(
    model: MetaThresholdGNN,
    dataset: list[MetaPopulationGraph],
    indices: list[int],
) -> dict[str, float]:
    if not indices:
        return {"node_mae": 0.0, "candidate_node_mae": 0.0, "global_mae": 0.0}

    model.eval()
    node_errors = []
    candidate_node_errors = []
    global_errors = []
    with torch.no_grad():
        for idx in indices:
            sample = dataset[idx]
            pred = model(sample)
            node_target = sample.node_thresholds
            global_target = torch.tensor(float(sample.global_threshold), dtype=torch.float32)
            node_errors.append((pred["node_thresholds"] - node_target).abs().mean().item())
            candidate_node_errors.append((pred["candidate_node_thresholds_v"] - node_target).abs().mean().item())
            global_errors.append((pred["global_threshold"] - global_target).abs().item())

    return {
        "node_mae": float(np.mean(node_errors)),
        "candidate_node_mae": float(np.mean(candidate_node_errors)),
        "global_mae": float(np.mean(global_errors)),
    }


def train_model(
    dataset: list[MetaPopulationGraph],
    config: TrainingConfig | None = None,
) -> tuple[MetaThresholdGNN, dict[str, object]]:
    if not dataset:
        raise ValueError("Dataset is empty.")

    config = config or TrainingConfig()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    train_idx, test_idx = split_dataset(len(dataset), config.train_fraction, config.seed)
    node_dim = int(dataset[0].node_features.shape[1])
    model = MetaThresholdGNN(
        node_dim=node_dim,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    loss_fn = nn.MSELoss()

    history = []
    for epoch in range(config.epochs):
        model.train()
        losses = []
        for idx in train_idx:
            sample = dataset[idx]
            pred = model(sample)
            node_target = sample.node_thresholds
            global_target = torch.tensor(float(sample.global_threshold), dtype=torch.float32)
            node_loss = loss_fn(pred["node_thresholds"], node_target)
            candidate_loss = loss_fn(pred["candidate_node_thresholds_v"], node_target)
            global_loss = loss_fn(pred["global_threshold"], global_target)
            loss = (
                config.node_loss_weight * node_loss
                + config.candidate_loss_weight * candidate_loss
                + config.global_loss_weight * global_loss
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.item()))

        train_metrics = evaluate(model, dataset, train_idx)
        test_metrics = evaluate(model, dataset, test_idx)
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(np.mean(losses) if losses else 0.0),
                "train_node_mae": train_metrics["node_mae"],
                "train_candidate_node_mae": train_metrics["candidate_node_mae"],
                "train_global_mae": train_metrics["global_mae"],
                "test_node_mae": test_metrics["node_mae"],
                "test_candidate_node_mae": test_metrics["candidate_node_mae"],
                "test_global_mae": test_metrics["global_mae"],
            }
        )

    train_threshold_comparison = compare_thresholds(model, dataset, train_idx, split_name="train")
    test_threshold_comparison = compare_thresholds(model, dataset, test_idx, split_name="test")
    threshold_comparison = {
        **test_threshold_comparison,
        "train_records": train_threshold_comparison["records"],
        "test_records": test_threshold_comparison["records"],
        "records": [*train_threshold_comparison["records"], *test_threshold_comparison["records"]],
    }

    result = {
        "history": history,
        "train_indices": train_idx,
        "test_indices": test_idx,
        "training_config": asdict(config),
        "test_metrics": evaluate(model, dataset, test_idx),
        "threshold_comparison": threshold_comparison,
    }
    return model, result


def save_checkpoint(
    output_dir: str | Path,
    model: MetaThresholdGNN,
    dataset: list[MetaPopulationGraph],
    sim_config: SimulationConfig,
    train_result: dict[str, object],
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    first_graph = dataset[0]
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": {
                "node_dim": int(first_graph.node_features.shape[1]),
                "edge_dim": int(first_graph.edge_attr.shape[-1]),
                "hidden_dim": int(model.hidden_dim),
                "num_layers": int(model.num_layers),
            },
            "simulation_config": asdict(sim_config),
            "training_result": train_result,
        },
        output / "model.pt",
    )
    with (output / "result.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "simulation_config": asdict(sim_config),
                **train_result,
            },
            fh,
            indent=2,
        )


def train_from_scratch(
    num_graphs: int = 24,
    graph_kwargs: dict[str, object] | None = None,
    sim_config: SimulationConfig | None = None,
    train_config: TrainingConfig | None = None,
    output_dir: str | Path | None = None,
) -> tuple[MetaThresholdGNN, list[MetaPopulationGraph], dict[str, object]]:
    sim_config = sim_config or SimulationConfig()
    dataset = build_dataset(num_graphs=num_graphs, graph_kwargs=graph_kwargs, sim_config=sim_config)
    model, result = train_model(dataset, train_config)
    if output_dir is not None:
        save_checkpoint(output_dir, model, dataset, sim_config, result)
    return model, dataset, result


def predict_one(
    model: MetaThresholdGNN,
    graph: MetaPopulationGraph,
    alpha: float = 1.0,
    temperature: float = 0.10,
) -> dict[str, torch.Tensor]:
    return infer_thresholds(model, graph, alpha=alpha, temperature=temperature)
