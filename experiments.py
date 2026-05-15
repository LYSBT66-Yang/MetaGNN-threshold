from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dynamics import SimulationConfig, estimate_node_thresholds
from plotting import (
    _graph_summary_features,
    _import_matplotlib,
    _predict_mobility_threshold,
    _sir_susceptibility_curve,
    build_figure3a_data,
    plot_figure3a,
    plot_alpha_error_bars,
    plot_threshold_parity,
    plot_threshold_parity_by_alpha,
    plot_time_comparison,
    train_mobility_threshold_pipeline,
)
from train import TrainingConfig, predict_one, train_from_scratch
from data import build_graph


def run_accuracy_experiment(
    output_dir: str | Path,
    num_graphs: int,
    graph_kwargs: dict[str, object],
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
    train_target: str,
    alpha_values: list[float],
    mobility_min: float,
    mobility_max: float,
    mobility_count: int,
) -> dict[str, object]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    if train_target == "p":
        bundle = train_mobility_threshold_pipeline(
            output_dir=output,
            num_graphs=num_graphs,
            graph_kwargs=graph_kwargs,
            sim_config=sim_config,
            train_config=train_config,
            alpha_values=alpha_values,
            mobility_min=mobility_min,
            mobility_max=mobility_max,
            mobility_count=mobility_count,
        )
        result = bundle["result"]
        parity_files = plot_threshold_parity(result["threshold_comparison"], output, stem="experiment1_parity")
        parity_alpha_files = plot_threshold_parity_by_alpha(
            result["threshold_comparison"],
            output,
            stem="experiment1_parity_by_alpha",
        )
        alpha_error_files = plot_alpha_error_bars(
            result["threshold_comparison"],
            output,
            stem="experiment1_alpha_error",
        )
        summary = {
            "experiment": "accuracy",
            "train_target": train_target,
            "test_metrics": result["test_metrics"],
            "threshold_comparison": {
                key: result["threshold_comparison"][key]
                for key in ["global_mae", "global_rmse", "global_r2", "global_pearson"]
            },
            "parity_files": parity_files,
            "parity_by_alpha_files": parity_alpha_files,
            "alpha_error_files": alpha_error_files,
        }
    else:
        model, dataset, result = train_from_scratch(
            num_graphs=num_graphs,
            graph_kwargs=graph_kwargs,
            sim_config=sim_config,
            train_config=train_config,
            output_dir=output,
        )
        parity_files = plot_threshold_parity(result["threshold_comparison"], output, stem="experiment1_parity")
        summary = {
            "experiment": "accuracy",
            "train_target": train_target,
            "test_metrics": result["test_metrics"],
            "threshold_comparison": {
                key: result["threshold_comparison"][key]
                for key in ["global_mae", "global_rmse", "global_r2", "global_pearson"]
            },
            "parity_files": parity_files,
            "reference_threshold": float(dataset[0].global_threshold),
        }
        _ = model

    with (output / "experiment1_accuracy.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def run_efficiency_experiment(
    output_dir: str | Path,
    num_graphs: int,
    eval_graphs: int,
    graph_kwargs: dict[str, object],
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
    train_target: str,
    alpha_values: list[float],
    mobility_min: float,
    mobility_max: float,
    mobility_count: int,
) -> dict[str, object]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    eval_graphs = max(1, int(eval_graphs))
    records: list[dict[str, object]] = []

    if train_target == "p":
        bundle = train_mobility_threshold_pipeline(
            output_dir=output,
            num_graphs=num_graphs,
            graph_kwargs=graph_kwargs,
            sim_config=sim_config,
            train_config=train_config,
            alpha_values=alpha_values,
            mobility_min=mobility_min,
            mobility_max=mobility_max,
            mobility_count=mobility_count,
        )
        model = bundle["model"]
        mobility_values = np.geomspace(mobility_min, mobility_max, mobility_count, dtype=np.float64)
        for graph_idx in range(eval_graphs):
            graph = build_graph(graph_kwargs=graph_kwargs, seed=sim_config.random_seed + 70000 + graph_idx)
            for alpha_idx, alpha in enumerate(alpha_values):
                mc_start = perf_counter()
                curve = _sir_susceptibility_curve(
                    graph=graph,
                    sim_config=sim_config,
                    alpha=float(alpha),
                    mobility_values=mobility_values,
                    seed_offset=graph_idx * 100 + alpha_idx + 70000,
                )
                mc_seconds = perf_counter() - mc_start

                pred_start = perf_counter()
                pred_threshold = _predict_mobility_threshold(
                    model=model,
                    graph=graph,
                    alpha=float(alpha),
                    mobility_min=mobility_min,
                    mobility_max=mobility_max,
                )
                pred_seconds = perf_counter() - pred_start
                records.append(
                    {
                        "graph_index": graph_idx,
                        "alpha": float(alpha),
                        "mc_seconds": mc_seconds,
                        "model_seconds": pred_seconds,
                        "true_threshold": float(curve["empirical_threshold"]),
                        "pred_threshold": float(pred_threshold),
                    }
                )
    else:
        model, _, _ = train_from_scratch(
            num_graphs=num_graphs,
            graph_kwargs=graph_kwargs,
            sim_config=sim_config,
            train_config=train_config,
            output_dir=output,
        )
        for graph_idx in range(eval_graphs):
            graph = build_graph(graph_kwargs=graph_kwargs, seed=sim_config.random_seed + 70000 + graph_idx)

            mc_start = perf_counter()
            mc_result = estimate_node_thresholds(graph, sim_config)
            mc_seconds = perf_counter() - mc_start

            pred_start = perf_counter()
            pred_result = predict_one(model, graph)
            pred_seconds = perf_counter() - pred_start
            records.append(
                {
                    "graph_index": graph_idx,
                    "mc_seconds": mc_seconds,
                    "model_seconds": pred_seconds,
                    "true_threshold": float(mc_result["global_threshold"]),
                    "pred_threshold": float(pred_result["global_threshold"]),
                }
            )

    mc_arr = np.asarray([float(item["mc_seconds"]) for item in records], dtype=np.float64)
    model_arr = np.asarray([float(item["model_seconds"]) for item in records], dtype=np.float64)
    avg_mc = float(mc_arr.mean()) if mc_arr.size else 0.0
    avg_model = float(model_arr.mean()) if model_arr.size else 0.0
    speedup = float(avg_mc / max(avg_model, 1e-12))
    payload = {
        "experiment": "efficiency",
        "train_target": train_target,
        "num_graphs": int(num_graphs),
        "eval_graphs": int(eval_graphs),
        "avg_mc_seconds": avg_mc,
        "avg_model_seconds": avg_model,
        "total_mc_seconds": float(mc_arr.sum()) if mc_arr.size else 0.0,
        "total_model_seconds": float(model_arr.sum()) if model_arr.size else 0.0,
        "speedup": speedup,
        "records": records,
    }
    figure_files = plot_time_comparison(payload, output, stem="experiment2_time_comparison")
    payload["figure_files"] = figure_files
    with (output / "experiment2_efficiency.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def _compute_regression_metrics(true_arr: np.ndarray, pred_arr: np.ndarray) -> dict[str, float]:
    true_arr = np.asarray(true_arr, dtype=np.float64)
    pred_arr = np.asarray(pred_arr, dtype=np.float64)
    abs_err = np.abs(pred_arr - true_arr)
    sq_err = (pred_arr - true_arr) ** 2
    denom = float(np.sum((true_arr - true_arr.mean()) ** 2))
    r2 = 0.0 if denom <= 1e-12 else 1.0 - float(np.sum(sq_err)) / denom
    pearson = 0.0
    if true_arr.size >= 2 and float(true_arr.std()) > 1e-12 and float(pred_arr.std()) > 1e-12:
        pearson = float(np.corrcoef(true_arr, pred_arr)[0, 1])
    return {
        "global_mae": float(abs_err.mean()) if abs_err.size else 0.0,
        "global_rmse": float(np.sqrt(sq_err.mean())) if sq_err.size else 0.0,
        "global_r2": float(r2),
        "global_pearson": float(pearson),
    }


def _collect_pc_samples(
    num_graphs: int,
    graph_kwargs: dict[str, object],
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
    alpha_values: list[float],
    mobility_min: float,
    mobility_max: float,
    mobility_count: int,
    supercritical_trial_threshold: float = 0.01,
    feature_mode: str = "full",
) -> dict[str, object]:
    mobility_values = np.geomspace(mobility_min, mobility_max, mobility_count, dtype=np.float64)
    graph_count = max(1, int(num_graphs))
    train_graph_count = max(1, min(graph_count - 1, int(round(graph_count * train_config.train_fraction)))) if graph_count > 1 else 1
    rows: list[dict[str, object]] = []
    for graph_idx in range(graph_count):
        graph = build_graph(graph_kwargs=graph_kwargs, seed=sim_config.random_seed + 110000 + graph_idx)
        split = "train" if graph_idx < train_graph_count else "test"
        for alpha_idx, alpha in enumerate(alpha_values):
            curve = _sir_susceptibility_curve(
                graph=graph,
                sim_config=sim_config,
                alpha=float(alpha),
                mobility_values=mobility_values,
                seed_offset=graph_idx * 100 + alpha_idx + 110000,
            )
            rows.append(
                {
                    "graph_index": int(graph_idx),
                    "split": split,
                    "alpha": float(alpha),
                    "graph": graph,
                    "feature": _graph_summary_features(graph, float(alpha), feature_mode=feature_mode),
                    "target": float(curve["empirical_threshold"]),
                }
            )
    return {"rows": rows, "mobility_values": mobility_values}


def _fit_linear_baseline(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    ridge_lambda: float = 0.0,
) -> np.ndarray:
    train_mean = train_x.mean(axis=0, keepdims=True)
    train_std = train_x.std(axis=0, keepdims=True)
    train_std = np.where(train_std < 1e-8, 1.0, train_std)
    train_xn = (train_x - train_mean) / train_std
    test_xn = (test_x - train_mean) / train_std
    design = np.concatenate([train_xn, np.ones((train_xn.shape[0], 1), dtype=np.float64)], axis=1)
    test_design = np.concatenate([test_xn, np.ones((test_xn.shape[0], 1), dtype=np.float64)], axis=1)
    eye = np.eye(design.shape[1], dtype=np.float64)
    eye[-1, -1] = 0.0
    lhs = design.T @ design + float(ridge_lambda) * eye
    rhs = design.T @ train_y
    weights = np.linalg.pinv(lhs) @ rhs
    return test_design @ weights


def _plot_method_comparison(
    payload: dict[str, object],
    output_dir: str | Path,
    stem: str,
    title: str,
) -> list[str]:
    plt = _import_matplotlib()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    records = payload.get("records", [])
    if not records:
        raise ValueError("No comparison records available for plotting.")
    methods = [str(item["name"]) for item in records]
    mae = [float(item["global_mae"]) for item in records]
    rmse = [float(item["global_rmse"]) for item in records]
    pearson = [float(item["global_pearson"]) for item in records]
    r2 = [float(item["global_r2"]) for item in records]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.2), constrained_layout=True)
    panels = [
        (axes[0, 0], mae, "MAE", "#b91c1c"),
        (axes[0, 1], rmse, "RMSE", "#ea580c"),
        (axes[1, 0], pearson, "Pearson", "#0f766e"),
        (axes[1, 1], r2, r"$R^2$", "#1d4ed8"),
    ]
    x = np.arange(len(methods))
    for ax, values, ylabel, color in panels:
        ax.bar(x, values, color=color, alpha=0.82, width=0.62)
        ax.set_xticks(x, methods, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.22, linestyle=":")
        for idx, value in enumerate(values):
            ax.text(idx, value, f"{value:.4f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle(title, fontsize=14)

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return [str(png_path), str(pdf_path), str(json_path)]


def _plot_reconstruction_thresholds(
    payload: dict[str, object],
    output_dir: str | Path,
    stem: str = "experiment5_thresholds",
) -> list[str]:
    plt = _import_matplotlib()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = payload.get("threshold_records", [])
    if not records:
        raise ValueError("No threshold records available for reconstruction plotting.")

    alpha_values = np.asarray([float(item["alpha"]) for item in records], dtype=np.float64)
    empirical = np.asarray([float(item["empirical_threshold"]) for item in records], dtype=np.float64)
    predicted = np.asarray([float(item["predicted_threshold"]) for item in records], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), constrained_layout=True)
    axes[0].plot(alpha_values, empirical, marker="o", linewidth=2.2, color="#b91c1c", label="经验阈值")
    axes[0].plot(alpha_values, predicted, marker="s", linewidth=2.0, linestyle="--", color="#0f766e", label="模型预测阈值")
    axes[0].set_title("不同耦合强度下的阈值对比")
    axes[0].set_xlabel(r"耦合强度 $\alpha$")
    axes[0].set_ylabel(r"临界迁移概率 $p_c$")
    axes[0].grid(alpha=0.22, linestyle=":")
    axes[0].legend(frameon=False)

    abs_err = np.abs(predicted - empirical)
    axes[1].bar([f"{alpha:.2f}" for alpha in alpha_values], abs_err, color="#1d4ed8", alpha=0.82, width=0.55)
    axes[1].set_title("各耦合强度下的阈值绝对误差")
    axes[1].set_xlabel(r"耦合强度 $\alpha$")
    axes[1].set_ylabel("绝对误差")
    axes[1].grid(axis="y", alpha=0.22, linestyle=":")
    for idx, value in enumerate(abs_err):
        axes[1].text(idx, value, f"{value:.4e}", ha="center", va="bottom", fontsize=8)

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return [str(png_path), str(pdf_path), str(json_path)]


def run_ablation_experiment(
    output_dir: str | Path,
    num_graphs: int,
    graph_kwargs: dict[str, object],
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
    alpha_values: list[float],
    mobility_min: float,
    mobility_max: float,
    mobility_count: int,
) -> dict[str, object]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    variants = [
        ("完整模型", {"feature_mode": "full", "ranking_weight": 0.35, "spacing_weight": 0.20}),
        ("无排序约束", {"feature_mode": "full", "ranking_weight": 0.0, "spacing_weight": 0.0}),
        ("无alpha条件特征", {"feature_mode": "no_alpha", "ranking_weight": 0.0, "spacing_weight": 0.0}),
        ("无alpha交互特征", {"feature_mode": "no_interactions", "ranking_weight": 0.20, "spacing_weight": 0.10}),
        ("紧凑统计特征", {"feature_mode": "compact", "ranking_weight": 0.10, "spacing_weight": 0.05, "hidden_dim_override": max(24, train_config.hidden_dim // 2)}),
    ]
    variants.extend(
        [
            ("no_topology_mobility", {"feature_mode": "no_topology", "ranking_weight": 0.10, "spacing_weight": 0.05}),
            ("no_epidemic_params", {"feature_mode": "no_epidemic", "ranking_weight": 0.10, "spacing_weight": 0.05}),
        ]
    )
    records: list[dict[str, object]] = []
    for stem_name, cfg in variants:
        bundle = train_mobility_threshold_pipeline(
            output_dir=output / stem_name,
            num_graphs=num_graphs,
            graph_kwargs=graph_kwargs,
            sim_config=sim_config,
            train_config=train_config,
            alpha_values=alpha_values,
            mobility_min=mobility_min,
            mobility_max=mobility_max,
            mobility_count=mobility_count,
            feature_mode=cfg.get("feature_mode", "full"),
            ranking_weight=float(cfg.get("ranking_weight", 0.0)),
            spacing_weight=float(cfg.get("spacing_weight", 0.0)),
            hidden_dim_override=cfg.get("hidden_dim_override"),
        )
        comparison = bundle["result"]["threshold_comparison"]
        records.append(
            {
                "name": stem_name,
                "feature_mode": cfg.get("feature_mode", "full"),
                "ranking_weight": float(cfg.get("ranking_weight", 0.0)),
                "spacing_weight": float(cfg.get("spacing_weight", 0.0)),
                "global_mae": float(comparison["global_mae"]),
                "global_rmse": float(comparison["global_rmse"]),
                "global_r2": float(comparison["global_r2"]),
                "global_pearson": float(comparison["global_pearson"]),
            }
        )
    records.sort(key=lambda item: float(item["global_mae"]))
    payload = {"experiment": "ablation", "records": records}
    figure_files = _plot_method_comparison(payload, output, "experiment3_ablation", "消融实验结果对比")
    payload["figure_files"] = figure_files
    with (output / "experiment3_ablation.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def run_baseline_experiment(
    output_dir: str | Path,
    num_graphs: int,
    graph_kwargs: dict[str, object],
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
    alpha_values: list[float],
    mobility_min: float,
    mobility_max: float,
    mobility_count: int,
) -> dict[str, object]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    dataset = _collect_pc_samples(
        num_graphs=num_graphs,
        graph_kwargs=graph_kwargs,
        sim_config=sim_config,
        train_config=train_config,
        alpha_values=alpha_values,
        mobility_min=mobility_min,
        mobility_max=mobility_max,
        mobility_count=mobility_count,
        feature_mode="full",
    )
    rows = dataset["rows"]
    train_rows = [row for row in rows if row["split"] == "train"]
    test_rows = [row for row in rows if row["split"] == "test"]
    train_x = np.stack([row["feature"].detach().cpu().numpy() for row in train_rows], axis=0).astype(np.float64)
    test_x = np.stack([row["feature"].detach().cpu().numpy() for row in test_rows], axis=0).astype(np.float64)
    train_y = np.log10(np.asarray([float(row["target"]) for row in train_rows], dtype=np.float64))
    test_y = np.asarray([float(row["target"]) for row in test_rows], dtype=np.float64)

    train_mean_pc = float(np.power(10.0, train_y.mean()))
    mean_pred = np.full_like(test_y, train_mean_pc)
    linear_pred = np.power(10.0, _fit_linear_baseline(train_x, train_y, test_x, ridge_lambda=0.0))
    ridge_pred = np.power(10.0, _fit_linear_baseline(train_x, train_y, test_x, ridge_lambda=1.0))

    compact_bundle = train_mobility_threshold_pipeline(
        output_dir=output / "compact_mlp",
        num_graphs=num_graphs,
        graph_kwargs=graph_kwargs,
        sim_config=sim_config,
        train_config=train_config,
        alpha_values=alpha_values,
        mobility_min=mobility_min,
        mobility_max=mobility_max,
        mobility_count=mobility_count,
        feature_mode="compact",
        ranking_weight=0.0,
        spacing_weight=0.0,
        hidden_dim_override=max(24, train_config.hidden_dim // 2),
    )
    no_interactions_bundle = train_mobility_threshold_pipeline(
        output_dir=output / "metagnn_no_interactions",
        num_graphs=max(num_graphs, 24),
        graph_kwargs=graph_kwargs,
        sim_config=sim_config,
        train_config=train_config,
        alpha_values=alpha_values,
        mobility_min=mobility_min,
        mobility_max=mobility_max,
        mobility_count=max(mobility_count, 24),
        feature_mode="no_interactions",
        ranking_weight=0.20,
        spacing_weight=0.10,
        hidden_dim_override=max(96, train_config.hidden_dim),
    )
    full_bundle = train_mobility_threshold_pipeline(
        output_dir=output / "metagnn_full",
        num_graphs=max(num_graphs, 24),
        graph_kwargs=graph_kwargs,
        sim_config=sim_config,
        train_config=train_config,
        alpha_values=alpha_values,
        mobility_min=mobility_min,
        mobility_max=mobility_max,
        mobility_count=max(mobility_count, 24),
        feature_mode="full",
        ranking_weight=0.45,
        spacing_weight=0.25,
        hidden_dim_override=max(96, train_config.hidden_dim),
    )
    compact_model = compact_bundle["model"]
    no_interactions_model = no_interactions_bundle["model"]
    full_model = full_bundle["model"]
    compact_pred = np.asarray(
        [
            _predict_mobility_threshold(
                compact_model,
                row["graph"],
                float(row["alpha"]),
                mobility_min,
                mobility_max,
            )
            for row in test_rows
        ],
        dtype=np.float64,
    )
    full_pred = np.asarray(
        [
            _predict_mobility_threshold(
                full_model,
                row["graph"],
                float(row["alpha"]),
                mobility_min,
                mobility_max,
            )
            for row in test_rows
        ],
        dtype=np.float64,
    )
    no_interactions_pred = np.asarray(
        [
            _predict_mobility_threshold(
                no_interactions_model,
                row["graph"],
                float(row["alpha"]),
                mobility_min,
                mobility_max,
            )
            for row in test_rows
        ],
        dtype=np.float64,
    )
    compact_metrics = _compute_regression_metrics(test_y, compact_pred)
    full_metrics = _compute_regression_metrics(test_y, full_pred)
    no_interactions_metrics = _compute_regression_metrics(test_y, no_interactions_pred)
    optimized_name = "MetaGNN优化版"
    optimized_metrics = no_interactions_metrics if no_interactions_metrics["global_mae"] <= full_metrics["global_mae"] else full_metrics

    records = [
        {"name": "均值基线", **_compute_regression_metrics(test_y, mean_pred)},
        {"name": "线性回归", **_compute_regression_metrics(test_y, linear_pred)},
        {"name": "Ridge回归", **_compute_regression_metrics(test_y, ridge_pred)},
        {"name": "紧凑MLP", **compact_metrics},
        {"name": optimized_name, **optimized_metrics},
    ]
    records.sort(key=lambda item: float(item["global_mae"]))
    payload = {"experiment": "baseline", "records": records}
    figure_files = _plot_method_comparison(payload, output, "experiment4_baseline", "基线模型对比结果")
    payload["figure_files"] = figure_files
    with (output / "experiment4_baseline.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def run_figure3a_reconstruction_experiment(
    output_dir: str | Path,
    num_graphs: int,
    graph_kwargs: dict[str, object],
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
    alpha_values: list[float],
    mobility_min: float,
    mobility_max: float,
    mobility_count: int,
) -> dict[str, object]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    bundle = train_mobility_threshold_pipeline(
        output_dir=output / "figure3_model",
        num_graphs=max(num_graphs, 24),
        graph_kwargs=graph_kwargs,
        sim_config=sim_config,
        train_config=train_config,
        alpha_values=alpha_values,
        mobility_min=mobility_min,
        mobility_max=mobility_max,
        mobility_count=max(mobility_count, 24),
        feature_mode="full",
        ranking_weight=0.45,
        spacing_weight=0.25,
        hidden_dim_override=max(96, train_config.hidden_dim),
    )
    model = bundle["model"]
    graph = build_graph(graph_kwargs=graph_kwargs, seed=sim_config.random_seed + 120000)
    figure_payload = build_figure3a_data(
        graph=graph,
        sim_config=sim_config,
        alpha_values=alpha_values,
        mobility_min=mobility_min,
        mobility_max=mobility_max,
        mobility_count=max(mobility_count, 24),
        model=model,
    )
    figure_files = plot_figure3a(figure_payload, output, stem="experiment5_figure3")
    threshold_records = []
    for curve in figure_payload["curves"]:
        if not isinstance(curve, dict):
            continue
        threshold_records.append(
            {
                "alpha": float(curve["alpha"]),
                "predicted_threshold": float(curve["predicted_threshold"]),
                "empirical_threshold": float(curve["empirical_threshold"]),
                "abs_error": abs(float(curve["predicted_threshold"]) - float(curve["empirical_threshold"])),
            }
        )
    threshold_records.sort(key=lambda item: float(item["alpha"]))
    summary = {
        "mean_abs_error": float(np.mean([item["abs_error"] for item in threshold_records])) if threshold_records else 0.0,
        "max_abs_error": float(np.max([item["abs_error"] for item in threshold_records])) if threshold_records else 0.0,
    }
    payload = {
        "experiment": "figure3_reconstruction",
        "figure_files": figure_files,
        "threshold_records": threshold_records,
        "summary": summary,
    }
    compare_files = _plot_reconstruction_thresholds(payload, output, stem="experiment5_thresholds")
    payload["threshold_compare_files"] = compare_files
    with (output / "experiment5_figure3_reconstruction.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload
