from __future__ import annotations

import argparse
import os
from pathlib import Path
from pprint import pprint

from data import build_external_graph_kwargs, build_graph
from dynamics import SimulationConfig
from experiments import (
    run_ablation_experiment,
    run_accuracy_experiment,
    run_baseline_experiment,
    run_efficiency_experiment,
    run_figure3a_reconstruction_experiment,
)
from plotting import (
    build_and_plot_fig2,
    build_and_plot_figure3a,
    build_and_plot_manual_figure3a,
    build_and_plot_phase_transition,
    build_and_plot_rumor_fig2,
    plot_graph_overview,
    plot_framework_diagnostics,
    plot_threshold_parity,
    train_mobility_threshold_pipeline,
)
from train import TrainingConfig, predict_one, train_from_scratch


def configure_runtime() -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def build_parser() -> argparse.ArgumentParser:
    default_external_dir = Path(__file__).resolve().parent / "external_data" / "人造复合种群网络及其使用"
    parser = argparse.ArgumentParser(description="One-click MetaGNN experiment entrypoint")
    parser.add_argument("--task", choices=["train", "simulate", "phase", "figure3a", "figure3a_manual", "rumor_phase", "exp1", "exp2", "exp3", "exp4", "exp5", "all"], default="all")
    parser.add_argument("--train-target", choices=["alpha", "p"], default="p")
    parser.add_argument("--graph-source", choices=["random", "homogeneous", "external"], default="random")
    parser.add_argument("--num-graphs", type=int, default=16)
    parser.add_argument("--num-nodes", type=int, default=10)
    parser.add_argument("--edge-prob", type=float, default=0.3)
    parser.add_argument("--homogeneous-topology", choices=["ring", "complete", "path"], default="ring")
    parser.add_argument("--homogeneous-population", type=int, default=200)
    parser.add_argument("--homogeneous-beta", type=float, default=0.24)
    parser.add_argument("--homogeneous-mu", type=float, default=0.10)
    parser.add_argument("--homogeneous-mobility", type=float, default=0.12)
    parser.add_argument("--external-data-dir", default=str(default_external_dir))
    parser.add_argument("--external-population-column", type=int, default=0)
    parser.add_argument("--external-beta-min", type=float, default=0.10)
    parser.add_argument("--external-beta-max", type=float, default=0.42)
    parser.add_argument("--external-mu-min", type=float, default=0.08)
    parser.add_argument("--external-mu-max", type=float, default=0.25)
    parser.add_argument("--external-mobility-scale-min", type=float, default=0.85)
    parser.add_argument("--external-mobility-scale-max", type=float, default=1.15)
    parser.add_argument("--external-population-scale-min", type=float, default=0.97)
    parser.add_argument("--external-population-scale-max", type=float, default=1.03)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--alpha-count", type=int, default=12)
    parser.add_argument("--trials-per-alpha", type=int, default=16)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seeded-populations", type=int, default=1)
    parser.add_argument("--rumor-seed-spreaders", type=int, default=1)
    parser.add_argument("--rumor-travel-scale", type=float, default=4.0)
    parser.add_argument("--rumor-activation-fraction", type=float, default=0.35)
    parser.add_argument("--rumor-contact-rate", type=float, default=10.0)
    parser.add_argument("--rumor-ignition-spreaders", type=int, default=3)
    parser.add_argument("--rumor-activation-gain", type=float, default=18.0)
    parser.add_argument("--rumor-resistance-mean", type=float, default=0.16)
    parser.add_argument("--rumor-resistance-std", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--beta-scales", default="0.8,1.0,1.2")
    parser.add_argument("--temperature", type=float, default=0.10)
    parser.add_argument("--figure3a-alphas", default="0.6,0.8,1.0")
    parser.add_argument("--figure3a-mobility-min", type=float, default=1e-4)
    parser.add_argument("--figure3a-mobility-max", type=float, default=5e-3)
    parser.add_argument("--figure3a-mobility-count", type=int, default=22)
    parser.add_argument("--figure3a-known-threshold", type=float, default=0.01)
    parser.add_argument("--eval-graphs", type=int, default=6)
    parser.add_argument("--output", default="e:\\develop\\MetaGNN-Threshold\\runs\\demo")
    return parser


def resolve_graph_kwargs(args: argparse.Namespace) -> dict[str, object]:
    if args.graph_source == "homogeneous":
        return {
            "graph_source": "homogeneous",
            "num_nodes": args.num_nodes,
            "topology": args.homogeneous_topology,
            "population_size": args.homogeneous_population,
            "beta": args.homogeneous_beta,
            "mu": args.homogeneous_mu,
            "mobility": args.homogeneous_mobility,
        }
    if args.graph_source == "external":
        return build_external_graph_kwargs(
            data_dir=args.external_data_dir,
            population_column=args.external_population_column,
            beta_min=args.external_beta_min,
            beta_max=args.external_beta_max,
            mu_min=args.external_mu_min,
            mu_max=args.external_mu_max,
            mobility_scale_min=args.external_mobility_scale_min,
            mobility_scale_max=args.external_mobility_scale_max,
            population_scale_min=args.external_population_scale_min,
            population_scale_max=args.external_population_scale_max,
        )
    return {
        "graph_source": "random",
        "num_nodes": args.num_nodes,
        "edge_prob": args.edge_prob,
    }


def resolve_rumor_graph_kwargs(args: argparse.Namespace) -> dict[str, object]:
    return {
        "graph_source": "homogeneous",
        "num_nodes": args.num_nodes,
        "topology": args.homogeneous_topology,
        "population_size": args.homogeneous_population,
        "beta": args.homogeneous_beta,
        "mu": args.homogeneous_mu,
        "mobility": args.homogeneous_mobility,
    }


def maybe_plot_external_graph(output_dir: str | Path, graph_kwargs: dict[str, object], seed: int) -> None:
    if graph_kwargs.get("graph_source") != "external":
        return
    graph = build_graph(graph_kwargs=graph_kwargs, seed=seed)
    overview_paths = plot_graph_overview(graph, output_dir, stem="external_graph_overview")
    print("\nExternal graph overview:")
    for path in overview_paths:
        print(path)


def try_plot(label: str, plot_fn, *args, **kwargs):
    try:
        paths = plot_fn(*args, **kwargs)
    except ModuleNotFoundError as exc:
        print(f"\nSkipping {label}: {exc}")
        return None
    print(f"\n{label}:")
    for path in paths:
        print(path)
    return paths


def run_training(
    output_dir: str | Path,
    num_graphs: int,
    graph_kwargs: dict[str, object],
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
    train_target: str,
    figure3a_alphas: list[float],
    mobility_min: float,
    mobility_max: float,
    mobility_count: int,
):
    if train_target == "p":
        bundle = train_mobility_threshold_pipeline(
            output_dir=output_dir,
            num_graphs=num_graphs,
            graph_kwargs=graph_kwargs,
            sim_config=sim_config,
            train_config=train_config,
            alpha_values=figure3a_alphas,
            mobility_min=mobility_min,
            mobility_max=mobility_max,
            mobility_count=mobility_count,
        )
        result = bundle["result"]
        print("Training finished. Test metrics:")
        pprint(result["test_metrics"])
        print("\nMobility-threshold comparison on held-out graph-alpha pairs:")
        pprint(
            {
                key: result["threshold_comparison"][key]
                for key in ["global_mae", "global_rmse", "global_r2", "global_pearson"]
            }
        )
        try_plot("Mobility-threshold parity plot", plot_threshold_parity, result["threshold_comparison"], output_dir)
        maybe_plot_external_graph(output_dir, graph_kwargs, sim_config.random_seed + 999)
        return bundle["model"]

    model, dataset, result = train_from_scratch(
        num_graphs=num_graphs,
        graph_kwargs=graph_kwargs,
        sim_config=sim_config,
        train_config=train_config,
        output_dir=output_dir,
    )

    print("Training finished. Test metrics:")
    pprint(result["test_metrics"])
    print("\nThreshold comparison on held-out graphs:")
    pprint({key: result["threshold_comparison"][key] for key in ["global_mae", "global_rmse", "global_r2", "global_pearson"]})

    try_plot("Threshold parity plot", plot_threshold_parity, result["threshold_comparison"], output_dir)

    maybe_plot_external_graph(output_dir, graph_kwargs, sim_config.random_seed + 999)
    test_graph = build_graph(graph_kwargs=graph_kwargs, seed=sim_config.random_seed + 999)
    prediction = predict_one(model, test_graph)
    try_plot("Framework diagnostics", plot_framework_diagnostics, prediction, output_dir)
    print("\nPredicted node thresholds:")
    print(prediction["node_thresholds"])
    print("Predicted global threshold:", float(prediction["global_threshold"]))
    print("Predicted spread probability:", float(prediction["global_spread_probability"]))
    print("\nReference train-sample global threshold:", dataset[0].global_threshold)
    return model


def run_simulation(
    output_dir: str | Path,
    graph_kwargs: dict[str, object],
    sim_config: SimulationConfig,
    beta_scales: list[float],
    temperature: float,
    model=None,
) -> None:
    maybe_plot_external_graph(output_dir, graph_kwargs, sim_config.random_seed)
    try_plot(
        "Simulation and plotting finished",
        build_and_plot_fig2,
        output_dir=output_dir,
        sim_config=sim_config,
        beta_scales=beta_scales,
        graph_kwargs=graph_kwargs,
        model=model,
        temperature=temperature,
    )


def run_phase_plot(output_dir: str | Path, graph_kwargs: dict[str, object], sim_config: SimulationConfig) -> None:
    maybe_plot_external_graph(output_dir, graph_kwargs, sim_config.random_seed)
    try_plot(
        "Phase-transition plotting finished",
        build_and_plot_phase_transition,
        output_dir=output_dir,
        sim_config=sim_config,
        graph_kwargs=graph_kwargs,
    )


def run_rumor_phase_plot(
    output_dir: str | Path,
    graph_kwargs: dict[str, object],
    sim_config: SimulationConfig,
    beta_scales: list[float],
) -> None:
    try_plot(
        "Rumor Fig.2-style plotting finished",
        build_and_plot_rumor_fig2,
        output_dir=output_dir,
        sim_config=sim_config,
        beta_scales=beta_scales,
        graph_kwargs=graph_kwargs,
    )


def run_figure3a_plot(
    output_dir: str | Path,
    graph_kwargs: dict[str, object],
    sim_config: SimulationConfig,
    alpha_values: list[float],
    mobility_min: float,
    mobility_max: float,
    mobility_count: int,
    known_fraction_threshold: float,
    num_graphs: int,
    train_config: TrainingConfig,
    temperature: float,
) -> None:
    maybe_plot_external_graph(output_dir, graph_kwargs, sim_config.random_seed)
    try_plot(
        "Figure 3A plotting finished",
        build_and_plot_figure3a,
        output_dir=output_dir,
        sim_config=sim_config,
        graph_kwargs=graph_kwargs,
        alpha_values=alpha_values,
        mobility_min=mobility_min,
        mobility_max=mobility_max,
        mobility_count=mobility_count,
        known_fraction_threshold=known_fraction_threshold,
        num_graphs=num_graphs,
        train_config=train_config,
        temperature=temperature,
    )


def main() -> None:
    configure_runtime()
    args = build_parser().parse_args()

    sim_config = SimulationConfig(
        alpha_count=args.alpha_count,
        trials_per_alpha=args.trials_per_alpha,
        steps=args.steps,
        seeded_population_count=args.seeded_populations,
        rumor_seed_spreaders=args.rumor_seed_spreaders,
        rumor_travel_scale=args.rumor_travel_scale,
        rumor_activation_fraction=args.rumor_activation_fraction,
        rumor_contact_rate=args.rumor_contact_rate,
        rumor_ignition_spreaders=args.rumor_ignition_spreaders,
        rumor_activation_gain=args.rumor_activation_gain,
        rumor_resistance_mean=args.rumor_resistance_mean,
        rumor_resistance_std=args.rumor_resistance_std,
        random_seed=args.seed,
    )
    train_config = TrainingConfig(epochs=args.epochs, seed=args.seed)
    graph_kwargs = resolve_graph_kwargs(args)
    rumor_graph_kwargs = resolve_rumor_graph_kwargs(args)
    beta_scales = [float(item) for item in args.beta_scales.split(",") if item.strip()]
    figure3a_alphas = [float(item) for item in args.figure3a_alphas.split(",") if item.strip()]
    output_dir = Path(args.output)

    trained_model = None
    if args.task in {"train", "all"}:
        trained_model = run_training(
            output_dir,
            args.num_graphs,
            graph_kwargs,
            sim_config,
            train_config,
            args.train_target,
            figure3a_alphas,
            args.figure3a_mobility_min,
            args.figure3a_mobility_max,
            args.figure3a_mobility_count,
        )
    if args.task == "exp1":
        summary = run_accuracy_experiment(
            output_dir=output_dir,
            num_graphs=args.num_graphs,
            graph_kwargs=graph_kwargs,
            sim_config=sim_config,
            train_config=train_config,
            train_target=args.train_target,
            alpha_values=figure3a_alphas,
            mobility_min=args.figure3a_mobility_min,
            mobility_max=args.figure3a_mobility_max,
            mobility_count=args.figure3a_mobility_count,
        )
        print("\nExperiment 1 summary:")
        pprint(summary)
    if args.task == "exp2":
        summary = run_efficiency_experiment(
            output_dir=output_dir,
            num_graphs=args.num_graphs,
            eval_graphs=args.eval_graphs,
            graph_kwargs=graph_kwargs,
            sim_config=sim_config,
            train_config=train_config,
            train_target=args.train_target,
            alpha_values=figure3a_alphas,
            mobility_min=args.figure3a_mobility_min,
            mobility_max=args.figure3a_mobility_max,
            mobility_count=args.figure3a_mobility_count,
        )
        print("\nExperiment 2 summary:")
        pprint(summary)
    if args.task == "exp3":
        summary = run_ablation_experiment(
            output_dir=output_dir,
            num_graphs=args.num_graphs,
            graph_kwargs=graph_kwargs,
            sim_config=sim_config,
            train_config=train_config,
            alpha_values=figure3a_alphas,
            mobility_min=args.figure3a_mobility_min,
            mobility_max=args.figure3a_mobility_max,
            mobility_count=args.figure3a_mobility_count,
        )
        print("\nExperiment 3 summary:")
        pprint(summary)
    if args.task == "exp4":
        summary = run_baseline_experiment(
            output_dir=output_dir,
            num_graphs=args.num_graphs,
            graph_kwargs=graph_kwargs,
            sim_config=sim_config,
            train_config=train_config,
            alpha_values=figure3a_alphas,
            mobility_min=args.figure3a_mobility_min,
            mobility_max=args.figure3a_mobility_max,
            mobility_count=args.figure3a_mobility_count,
        )
        print("\nExperiment 4 summary:")
        pprint(summary)
    if args.task == "exp5":
        summary = run_figure3a_reconstruction_experiment(
            output_dir=output_dir,
            num_graphs=args.num_graphs,
            graph_kwargs=graph_kwargs,
            sim_config=sim_config,
            train_config=train_config,
            alpha_values=figure3a_alphas,
            mobility_min=args.figure3a_mobility_min,
            mobility_max=args.figure3a_mobility_max,
            mobility_count=args.figure3a_mobility_count,
        )
        print("\nExperiment 5 summary:")
        pprint(summary)
    if args.task in {"simulate", "all"}:
        simulation_model = trained_model if args.train_target == "alpha" else None
        run_simulation(output_dir, graph_kwargs, sim_config, beta_scales, args.temperature, model=simulation_model)
    if args.task in {"phase", "all"}:
        run_phase_plot(output_dir, graph_kwargs, sim_config)
    if args.task in {"figure3a", "all"}:
        run_figure3a_plot(
            output_dir,
            graph_kwargs,
            sim_config,
            figure3a_alphas,
            args.figure3a_mobility_min,
            args.figure3a_mobility_max,
            args.figure3a_mobility_count,
            args.figure3a_known_threshold,
            args.num_graphs,
            train_config,
            args.temperature,
        )
    if args.task == "figure3a_manual":
        try_plot("Manual Figure 3A plotting finished", build_and_plot_manual_figure3a, output_dir=output_dir)
    if args.task in {"rumor_phase", "all"}:
        run_rumor_phase_plot(output_dir, rumor_graph_kwargs, sim_config, beta_scales)
    if args.task == "all":
        pprint(
            run_ablation_experiment(
                output_dir=output_dir / "exp3_ablation",
                num_graphs=args.num_graphs,
                graph_kwargs=graph_kwargs,
                sim_config=sim_config,
                train_config=train_config,
                alpha_values=figure3a_alphas,
                mobility_min=args.figure3a_mobility_min,
                mobility_max=args.figure3a_mobility_max,
                mobility_count=args.figure3a_mobility_count,
            )
        )
        pprint(
            run_baseline_experiment(
                output_dir=output_dir / "exp4_baseline",
                num_graphs=args.num_graphs,
                graph_kwargs=graph_kwargs,
                sim_config=sim_config,
                train_config=train_config,
                alpha_values=figure3a_alphas,
                mobility_min=args.figure3a_mobility_min,
                mobility_max=args.figure3a_mobility_max,
                mobility_count=args.figure3a_mobility_count,
            )
        )
        pprint(
            run_figure3a_reconstruction_experiment(
                output_dir=output_dir / "exp5_reconstruction",
                num_graphs=args.num_graphs,
                graph_kwargs=graph_kwargs,
                sim_config=sim_config,
                train_config=train_config,
                alpha_values=figure3a_alphas,
                mobility_min=args.figure3a_mobility_min,
                mobility_max=args.figure3a_mobility_max,
                mobility_count=args.figure3a_mobility_count,
            )
        )


if __name__ == "__main__":
    main()
