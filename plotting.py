from __future__ import annotations

import json
import hashlib
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
import torch
from torch import nn

from data import MetaPopulationGraph, build_graph
from dynamics import (
    SimulationConfig,
    estimate_node_thresholds,
    estimate_rumor_thresholds,
    simulate_rumor_cascade,
    simulate_metapop_sir,
)
from model import MetaThresholdGNN
from threshold import adoption_from_thresholds
from train import TrainingConfig


_SIR_CURVE_CACHE: dict[str, dict[str, np.ndarray | float]] = {}


def _import_matplotlib():
    try:
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is required for plotting. Install it first, then rerun the plot command."
        ) from exc
    candidate_fonts = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    selected = [font for font in candidate_fonts if font in available]
    if selected:
        plt.rcParams["font.sans-serif"] = selected + list(plt.rcParams.get("font.sans-serif", []))
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def clone_graph(graph: MetaPopulationGraph) -> MetaPopulationGraph:
    return MetaPopulationGraph(
        adjacency=graph.adjacency.clone(),
        edge_attr=graph.edge_attr.clone(),
        node_features=graph.node_features.clone(),
        populations=graph.populations.clone(),
        beta_intra=graph.beta_intra.clone(),
        mu=graph.mu.clone(),
        node_thresholds=None if graph.node_thresholds is None else graph.node_thresholds.clone(),
        global_threshold=graph.global_threshold,
    )


def apply_beta_scale(graph: MetaPopulationGraph, beta_scale: float) -> MetaPopulationGraph:
    scaled = clone_graph(graph)
    scaled.beta_intra = scaled.beta_intra * float(beta_scale)
    scaled.node_features[:, 1] = scaled.beta_intra
    scaled.node_features[:, 3] = scaled.beta_intra / torch.clamp(scaled.mu, min=1e-3)
    return scaled


def apply_target_mean_mobility(graph: MetaPopulationGraph, target_mobility: float) -> MetaPopulationGraph:
    scaled = clone_graph(graph)
    edge_attr = scaled.edge_attr.squeeze(-1)
    positive = edge_attr > 0
    if positive.any():
        current_mean = edge_attr[positive].mean()
        scale = float(target_mobility) / max(float(current_mean.item()), 1e-12)
        edge_attr = edge_attr * scale
        scaled.edge_attr = edge_attr.unsqueeze(-1)
    weighted_degree = scaled.edge_attr.squeeze(-1).sum(dim=1)
    scaled.node_features[:, 5] = weighted_degree / torch.clamp(weighted_degree.max(), min=1.0)
    return scaled


def _monotone_smooth(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    smooth = values.astype(np.float64, copy=True)
    if smooth.size >= 3:
        smooth[1:-1] = 0.25 * values[:-2] + 0.5 * values[1:-1] + 0.25 * values[2:]
    smooth = np.clip(smooth, 0.0, 1.0)
    return np.maximum.accumulate(smooth)


def _smooth_indicator(values: np.ndarray, passes: int = 2) -> np.ndarray:
    if values.size < 3:
        return values.astype(np.float64, copy=True)
    smooth = values.astype(np.float64, copy=True)
    for _ in range(max(int(passes), 1)):
        next_values = smooth.copy()
        next_values[1:-1] = 0.25 * smooth[:-2] + 0.5 * smooth[1:-1] + 0.25 * smooth[2:]
        smooth = next_values
    return np.clip(smooth, 0.0, None)


def _estimate_transition_threshold(
    mobility_values: np.ndarray,
    curve_values: np.ndarray,
) -> tuple[float, np.ndarray, float, int]:
    if mobility_values.size == 0 or curve_values.size == 0:
        return 0.0, np.zeros(0, dtype=np.float64)

    baseline_window = max(2, mobility_values.size // 10)
    plateau_window = max(2, mobility_values.size // 6)
    baseline = float(curve_values[:baseline_window].mean())
    plateau = float(curve_values[-plateau_window:].mean())
    amplitude = max(plateau - baseline, 1e-8)
    threshold_level = baseline + 0.2 * amplitude

    above = np.flatnonzero(curve_values >= threshold_level)
    if above.size == 0:
        threshold_idx = mobility_values.size - 1
        threshold = float(mobility_values[threshold_idx])
    else:
        threshold_idx = int(above[0])
        if threshold_idx == 0:
            threshold = float(mobility_values[0])
        else:
            x0 = float(mobility_values[threshold_idx - 1])
            x1 = float(mobility_values[threshold_idx])
            y0 = float(curve_values[threshold_idx - 1])
            y1 = float(curve_values[threshold_idx])
            if abs(y1 - y0) < 1e-10:
                threshold = x1
            else:
                frac = (threshold_level - y0) / (y1 - y0)
                frac = float(np.clip(frac, 0.0, 1.0))
                threshold = x0 + frac * (x1 - x0)

    slope_indicator = np.gradient(curve_values, np.log10(mobility_values))
    return threshold, slope_indicator, threshold_level, threshold_idx


def _interpolate_first_crossing(
    x_values: np.ndarray,
    y_values: np.ndarray,
    level: float,
) -> float | None:
    above = np.flatnonzero(y_values >= level)
    if above.size == 0:
        return None
    idx = int(above[0])
    if idx == 0:
        return float(x_values[0])
    x0 = float(x_values[idx - 1])
    x1 = float(x_values[idx])
    y0 = float(y_values[idx - 1])
    y1 = float(y_values[idx])
    if abs(y1 - y0) < 1e-10:
        return x1
    frac = (level - y0) / (y1 - y0)
    frac = float(np.clip(frac, 0.0, 1.0))
    return x0 + frac * (x1 - x0)


def _quadratic_peak_x(log_x: np.ndarray, y: np.ndarray, peak_idx: int) -> float:
    if peak_idx <= 0 or peak_idx >= log_x.size - 1:
        return float(10.0 ** log_x[peak_idx])
    xs = log_x[peak_idx - 1 : peak_idx + 2]
    ys = y[peak_idx - 1 : peak_idx + 2]
    a, b, _ = np.polyfit(xs, ys, deg=2)
    if abs(a) < 1e-12 or a >= 0.0:
        return float(10.0 ** log_x[peak_idx])
    vertex = float(np.clip(-b / (2.0 * a), xs.min(), xs.max()))
    return float(10.0 ** vertex)


def _simulate_metapop_sir_density(
    graph: MetaPopulationGraph,
    mobility: float,
    alpha: float,
    sim_config: SimulationConfig,
    rng: np.random.Generator,
) -> float:
    scaled_graph = apply_target_mean_mobility(graph, float(mobility))
    result = simulate_metapop_sir(scaled_graph, float(alpha), sim_config, rng)
    populations = scaled_graph.populations.detach().cpu().numpy().astype(np.float64)
    recovered_ratio = result["recovered_ratio"].astype(np.float64)
    return float(np.sum(recovered_ratio * populations) / max(float(populations.sum()), 1.0))


def _simulate_metapop_sir_density_batch(
    graph: MetaPopulationGraph,
    mobility: float,
    alpha: float,
    sim_config: SimulationConfig,
    rng: np.random.Generator,
    trials: int,
) -> np.ndarray:
    scaled_graph = apply_target_mean_mobility(graph, float(mobility))
    populations = scaled_graph.populations.detach().cpu().numpy().astype(np.int64)
    beta = scaled_graph.beta_intra.detach().cpu().numpy().astype(np.float64)
    mu = scaled_graph.mu.detach().cpu().numpy().astype(np.float64)
    mobility_matrix = scaled_graph.edge_attr.squeeze(-1).detach().cpu().numpy().astype(np.float64)
    n = int(scaled_graph.num_nodes)
    trials = max(int(trials), 1)

    infected = np.zeros((trials, n), dtype=np.int64)
    seed_count = sim_config.seeded_population_count
    if seed_count is None:
        seed_mask = np.ones((trials, n), dtype=bool)
    else:
        seed_count = max(1, min(int(seed_count), n))
        seed_mask = np.zeros((trials, n), dtype=bool)
        for trial_idx in range(trials):
            seed_nodes = rng.choice(n, size=seed_count, replace=False)
            seed_mask[trial_idx, seed_nodes] = True

    infected_seed = np.maximum(1, np.round(populations * sim_config.seed_infected_fraction).astype(np.int64))
    infected[:, :] = np.where(seed_mask, infected_seed[None, :], 0)
    susceptible = populations[None, :] - infected
    recovered = np.zeros((trials, n), dtype=np.int64)

    for _ in range(max(int(sim_config.steps), 1)):
        infected_ratio = infected / np.maximum(populations[None, :], 1)
        local_force = infected_ratio * beta[None, :]
        imported_force = float(alpha) * infected_ratio @ mobility_matrix.T
        infection_prob = 1.0 - np.exp(-(local_force + imported_force))
        infection_prob = np.clip(infection_prob, 0.0, 1.0)
        new_infections = rng.binomial(susceptible, infection_prob)
        recoveries = rng.binomial(infected, np.clip(mu[None, :], 0.0, 1.0))
        susceptible = susceptible - new_infections
        infected = infected + new_infections - recoveries
        recovered = recovered + recoveries
        if int(infected.sum()) == 0:
            break

    recovered_ratio = recovered / np.maximum(populations[None, :], 1)
    nonseed_mask = (~seed_mask).astype(np.float64)
    nonseed_population = np.sum(populations[None, :] * nonseed_mask, axis=1)
    nonseed_recovered = np.sum(recovered_ratio * populations[None, :] * nonseed_mask, axis=1)
    densities = nonseed_recovered / np.maximum(nonseed_population, 1.0)
    return densities.astype(np.float64)


def _graph_signature(graph: MetaPopulationGraph) -> str:
    digest = hashlib.sha1()
    for tensor in [graph.adjacency, graph.edge_attr, graph.populations, graph.beta_intra, graph.mu]:
        arr = tensor.detach().cpu().contiguous().numpy()
        digest.update(arr.shape.__repr__().encode("ascii"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def _sir_susceptibility_curve(
    graph: MetaPopulationGraph,
    sim_config: SimulationConfig,
    alpha: float,
    mobility_values: np.ndarray,
    seed_offset: int = 0,
) -> dict[str, np.ndarray | float]:
    cache_key = json.dumps(
        {
            "graph": _graph_signature(graph),
            "alpha": round(float(alpha), 10),
            "mobility": [round(float(x), 12) for x in mobility_values.tolist()],
            "trials": int(sim_config.trials_per_alpha),
            "steps": int(sim_config.steps),
            "seed_fraction": round(float(sim_config.seed_infected_fraction), 10),
            "seeded_population_count": sim_config.seeded_population_count,
            "outbreak_fraction": round(float(sim_config.outbreak_fraction), 10),
            "random_seed": int(sim_config.random_seed),
            "seed_offset": int(seed_offset),
        },
        sort_keys=True,
    )
    cached = _SIR_CURVE_CACHE.get(cache_key)
    if cached is not None:
        return {
            key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in cached.items()
        }

    rng = np.random.default_rng(sim_config.random_seed + seed_offset)
    density_mean: list[float] = []
    density_low: list[float] = []
    density_high: list[float] = []
    susceptibility: list[float] = []

    trials = max(int(sim_config.trials_per_alpha), 1)
    for mobility in mobility_values:
        densities = _simulate_metapop_sir_density_batch(
            graph=graph,
            mobility=float(mobility),
            alpha=float(alpha),
            sim_config=sim_config,
            rng=rng,
            trials=trials,
        )
        mean_density = float(densities.mean())
        density_mean.append(mean_density)
        density_low.append(float(np.quantile(densities, 0.05)))
        density_high.append(float(np.quantile(densities, 0.95)))
        second_moment = float(np.mean(densities * densities))
        variance = max(second_moment - mean_density * mean_density, 0.0)
        susceptibility.append(float(graph.num_nodes * variance / max(mean_density, 1e-12)))

    susceptibility_arr = _smooth_indicator(np.asarray(susceptibility, dtype=np.float64), passes=3)
    raw_mean_arr = _monotone_smooth(np.asarray(density_mean, dtype=np.float64))
    raw_low_arr = np.minimum(_monotone_smooth(np.asarray(density_low, dtype=np.float64)), raw_mean_arr)
    raw_high_arr = np.maximum(_monotone_smooth(np.asarray(density_high, dtype=np.float64)), raw_mean_arr)
    amplitude = float(raw_mean_arr[-1] - raw_mean_arr[0]) if raw_mean_arr.size else 0.0
    active_window = np.flatnonzero(raw_mean_arr >= float(raw_mean_arr[0] + 0.15 * max(amplitude, 1e-8)))
    if active_window.size:
        first_active = max(int(active_window[0]) - 1, 0)
        search = susceptibility_arr[first_active:]
        peak_idx = first_active + int(np.argmax(search))
    else:
        peak_idx = int(np.argmax(susceptibility_arr))
    threshold = _quadratic_peak_x(np.log10(mobility_values), susceptibility_arr, peak_idx)
    baseline_idx = max(0, min(int(peak_idx), raw_mean_arr.size - 1))
    baseline = float(raw_mean_arr[baseline_idx])
    ceiling = max(float(raw_mean_arr[-1] - baseline), 1e-8)
    mean_arr = np.clip((raw_mean_arr - baseline) / ceiling, 0.0, 1.0)
    low_arr = np.clip((raw_low_arr - baseline) / ceiling, 0.0, 1.0)
    high_arr = np.clip((raw_high_arr - baseline) / ceiling, 0.0, 1.0)
    mean_arr = _monotone_smooth(mean_arr)
    low_arr = np.minimum(_monotone_smooth(low_arr), mean_arr)
    high_arr = np.maximum(_monotone_smooth(high_arr), mean_arr)
    result = {
        "mean_arr": mean_arr,
        "low_arr": low_arr,
        "high_arr": high_arr,
        "raw_mean_arr": raw_mean_arr,
        "raw_low_arr": raw_low_arr,
        "raw_high_arr": raw_high_arr,
        "baseline_density": float(baseline),
        "susceptibility": susceptibility_arr,
        "empirical_threshold": float(threshold),
        "peak_index": float(peak_idx),
    }
    _SIR_CURVE_CACHE[cache_key] = {
        key: value.copy() if isinstance(value, np.ndarray) else value
        for key, value in result.items()
    }
    return result


def _evaluate_figure3a_fraction(
    graph: MetaPopulationGraph,
    mobility: float,
    alpha: float,
    sim_config: SimulationConfig,
    rng: np.random.Generator,
    supercritical_trial_threshold: float,
) -> tuple[float, float, float]:
    scaled_graph = apply_target_mean_mobility(graph, float(mobility))
    trial_fractions = []
    for _ in range(sim_config.trials_per_alpha):
        result = simulate_rumor_cascade(scaled_graph, float(alpha), sim_config, rng)
        activated_nonseed = result["activated_nonseed"].astype(np.float32)
        trial_fractions.append(float(activated_nonseed.mean()))

    trial_arr = np.asarray(trial_fractions, dtype=np.float64)
    qualifying = trial_arr >= float(supercritical_trial_threshold)
    if qualifying.any():
        stat_arr = trial_arr[qualifying]
        return (
            float(stat_arr.mean()),
            float(np.quantile(stat_arr, 0.05)),
            float(np.quantile(stat_arr, 0.95)),
        )
    return 0.0, 0.0, 0.0


def _build_figure3a_curve(
    graph: MetaPopulationGraph,
    sim_config: SimulationConfig,
    alpha: float,
    mobility_values: np.ndarray,
    supercritical_trial_threshold: float,
    seed_offset: int = 0,
) -> dict[str, np.ndarray | float]:
    local_rng = np.random.default_rng(sim_config.random_seed + seed_offset)
    figure3a_config = deepcopy(sim_config)
    figure3a_config.seeded_population_count = 1
    figure3a_config.rumor_activation_gain = max(sim_config.rumor_activation_gain, 26.0)
    figure3a_config.rumor_resistance_std = min(sim_config.rumor_resistance_std, 0.01)
    figure3a_config.rumor_travel_scale = max(sim_config.rumor_travel_scale, 5.0)

    mean_fraction: list[float] = []
    low_band: list[float] = []
    high_band: list[float] = []
    for mobility in mobility_values:
        mean_value, low_value, high_value = _evaluate_figure3a_fraction(
            graph=graph,
            mobility=float(mobility),
            alpha=float(alpha),
            sim_config=figure3a_config,
            rng=local_rng,
            supercritical_trial_threshold=supercritical_trial_threshold,
        )
        mean_fraction.append(mean_value)
        low_band.append(low_value)
        high_band.append(high_value)

    mean_arr = _monotone_smooth(np.asarray(mean_fraction, dtype=np.float64))
    low_arr = _monotone_smooth(np.asarray(low_band, dtype=np.float64))
    high_arr = _monotone_smooth(np.asarray(high_band, dtype=np.float64))
    low_arr = np.minimum(low_arr, mean_arr)
    high_arr = np.maximum(high_arr, mean_arr)
    empirical_threshold, slope, threshold_level, coarse_idx = _estimate_transition_threshold(mobility_values, mean_arr)

    left_idx = max(coarse_idx - 1, 0)
    right_idx = min(coarse_idx + 1, mobility_values.size - 1)
    if right_idx > left_idx:
        local_min = float(mobility_values[left_idx])
        local_max = float(mobility_values[right_idx])
        fine_mobility_values = np.geomspace(local_min, local_max, 15, dtype=np.float64)
        fine_mean_values: list[float] = []
        for fine_mobility in fine_mobility_values:
            fine_mean, _, _ = _evaluate_figure3a_fraction(
                graph=graph,
                mobility=float(fine_mobility),
                alpha=float(alpha),
                sim_config=figure3a_config,
                rng=local_rng,
                supercritical_trial_threshold=supercritical_trial_threshold,
            )
            fine_mean_values.append(fine_mean)
        fine_mean_arr = _monotone_smooth(np.asarray(fine_mean_values, dtype=np.float64))
        fine_above = np.flatnonzero(fine_mean_arr >= threshold_level)
        if fine_above.size > 0:
            fine_idx = int(fine_above[0])
            if fine_idx == 0:
                empirical_threshold = float(fine_mobility_values[0])
            else:
                x0 = float(fine_mobility_values[fine_idx - 1])
                x1 = float(fine_mobility_values[fine_idx])
                y0 = float(fine_mean_arr[fine_idx - 1])
                y1 = float(fine_mean_arr[fine_idx])
                if abs(y1 - y0) < 1e-10:
                    empirical_threshold = x1
                else:
                    frac = (threshold_level - y0) / (y1 - y0)
                    frac = float(np.clip(frac, 0.0, 1.0))
                    empirical_threshold = x0 + frac * (x1 - x0)

    return {
        "mean_arr": mean_arr,
        "low_arr": low_arr,
        "high_arr": high_arr,
        "slope": slope,
        "empirical_threshold": float(empirical_threshold),
    }


class MobilityThresholdRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def _tensor_stats_features(values: torch.Tensor) -> torch.Tensor:
    flat = values.reshape(-1).to(dtype=torch.float32)
    if flat.numel() == 0:
        return torch.zeros(8, dtype=torch.float32)
    quantiles = torch.quantile(flat, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], dtype=flat.dtype, device=flat.device))
    return torch.tensor(
        [
            float(flat.mean().item()),
            float(flat.std(unbiased=False).item()),
            float(flat.min().item()),
            float(flat.max().item()),
            float(quantiles[0].item()),
            float(quantiles[1].item()),
            float(quantiles[2].item()),
            float(quantiles[4].item()),
        ],
        dtype=torch.float32,
    )


def _graph_summary_features(
    graph: MetaPopulationGraph,
    alpha: float,
    feature_mode: str = "full",
) -> torch.Tensor:
    adjacency = graph.adjacency
    edge_attr = graph.edge_attr.squeeze(-1)
    node_features = graph.node_features

    degree = adjacency.sum(dim=1)
    weighted_degree = edge_attr.sum(dim=1)
    edge_positive = edge_attr[edge_attr > 0]
    mobility_mean = edge_positive.mean() if edge_positive.numel() else torch.tensor(0.0, dtype=torch.float32)
    local_r0 = graph.beta_intra / torch.clamp(graph.mu, min=1e-3)
    weighted_adj = edge_attr
    spectral_radius = float(torch.linalg.eigvals(weighted_adj).abs().max().item()) if weighted_adj.numel() else 0.0
    density = float(adjacency.sum().item() / max(graph.num_nodes * max(graph.num_nodes - 1, 1), 1))
    mobility_coupling = float(alpha) * float(mobility_mean.item())
    propagation_drive = float(alpha) * float((local_r0 * weighted_degree).mean().item())

    alpha_tensor = torch.tensor(float(alpha), dtype=torch.float32)
    scalar_features = torch.tensor(
        [
            float(graph.num_nodes),
            float(graph.populations.sum().item()),
            float(graph.populations.mean().item()),
            float(graph.populations.std(unbiased=False).item()),
            float(graph.beta_intra.mean().item()),
            float(graph.beta_intra.std(unbiased=False).item()),
            float(graph.mu.mean().item()),
            float(graph.mu.std(unbiased=False).item()),
            float(local_r0.mean().item()),
            float(local_r0.std(unbiased=False).item()),
            float(degree.mean().item()),
            float(degree.std(unbiased=False).item()),
            float(weighted_degree.mean().item()),
            float(weighted_degree.std(unbiased=False).item()),
            density,
            spectral_radius,
            float(alpha),
            float(alpha ** 2),
            mobility_coupling,
            propagation_drive,
            float(alpha) * float(local_r0.mean().item()),
            float(alpha) * float(weighted_degree.mean().item()),
        ],
        dtype=torch.float32,
    )
    structural_scalar = scalar_features[:16]
    alpha_scalar = scalar_features[16:]
    interaction_features = torch.stack(
        [
            alpha_tensor,
            alpha_tensor * node_features[:, 0].mean(),
            alpha_tensor * node_features[:, 3].mean(),
            alpha_tensor * node_features[:, 5].mean(),
        ]
    )

    feature_blocks = [
        node_features.mean(dim=0).to(dtype=torch.float32),
        node_features.std(dim=0, unbiased=False).to(dtype=torch.float32),
        _tensor_stats_features(graph.populations),
        _tensor_stats_features(graph.beta_intra),
        _tensor_stats_features(graph.mu),
        _tensor_stats_features(local_r0),
        _tensor_stats_features(degree),
        _tensor_stats_features(weighted_degree),
        _tensor_stats_features(edge_positive),
        scalar_features,
        interaction_features,
    ]
    if feature_mode == "full":
        return torch.cat(feature_blocks, dim=0)
    if feature_mode == "no_interactions":
        return torch.cat(feature_blocks[:-1], dim=0)
    if feature_mode == "no_alpha":
        reduced_blocks = feature_blocks[:-2] + [structural_scalar]
        return torch.cat(reduced_blocks, dim=0)
    if feature_mode == "compact":
        compact_blocks = [
            node_features.mean(dim=0).to(dtype=torch.float32),
            node_features.std(dim=0, unbiased=False).to(dtype=torch.float32),
            _tensor_stats_features(graph.populations),
            _tensor_stats_features(graph.beta_intra),
            _tensor_stats_features(graph.mu),
            _tensor_stats_features(degree),
            _tensor_stats_features(weighted_degree),
            structural_scalar,
            alpha_scalar[:2],
        ]
        return torch.cat(compact_blocks, dim=0)
    if feature_mode == "no_topology":
        epidemiology_scalar = torch.tensor(
            [
                float(graph.num_nodes),
                float(graph.populations.sum().item()),
                float(graph.populations.mean().item()),
                float(graph.populations.std(unbiased=False).item()),
                float(graph.beta_intra.mean().item()),
                float(graph.beta_intra.std(unbiased=False).item()),
                float(graph.mu.mean().item()),
                float(graph.mu.std(unbiased=False).item()),
                float(local_r0.mean().item()),
                float(local_r0.std(unbiased=False).item()),
                float(alpha),
                float(alpha ** 2),
                float(alpha) * float(local_r0.mean().item()),
            ],
            dtype=torch.float32,
        )
        return torch.cat(
            [
                node_features[:, :4].mean(dim=0).to(dtype=torch.float32),
                node_features[:, :4].std(dim=0, unbiased=False).to(dtype=torch.float32),
                _tensor_stats_features(graph.populations),
                _tensor_stats_features(graph.beta_intra),
                _tensor_stats_features(graph.mu),
                _tensor_stats_features(local_r0),
                epidemiology_scalar,
            ],
            dim=0,
        )
    if feature_mode == "no_epidemic":
        topology_scalar = torch.tensor(
            [
                float(graph.num_nodes),
                float(graph.populations.sum().item()),
                float(graph.populations.mean().item()),
                float(graph.populations.std(unbiased=False).item()),
                float(degree.mean().item()),
                float(degree.std(unbiased=False).item()),
                float(weighted_degree.mean().item()),
                float(weighted_degree.std(unbiased=False).item()),
                density,
                spectral_radius,
                float(alpha),
                float(alpha ** 2),
                mobility_coupling,
                float(alpha) * float(weighted_degree.mean().item()),
            ],
            dtype=torch.float32,
        )
        return torch.cat(
            [
                node_features[:, [0, 4, 5]].mean(dim=0).to(dtype=torch.float32),
                node_features[:, [0, 4, 5]].std(dim=0, unbiased=False).to(dtype=torch.float32),
                _tensor_stats_features(graph.populations),
                _tensor_stats_features(degree),
                _tensor_stats_features(weighted_degree),
                _tensor_stats_features(edge_positive),
                topology_scalar,
            ],
            dim=0,
        )
    raise ValueError(f"Unsupported feature_mode: {feature_mode}")


def _decode_log_threshold(log_threshold: torch.Tensor | float) -> torch.Tensor | float:
    if isinstance(log_threshold, torch.Tensor):
        return torch.pow(torch.tensor(10.0, dtype=log_threshold.dtype, device=log_threshold.device), log_threshold)
    return 10.0 ** float(log_threshold)


def _normalize_log_threshold(value: float, log_min: float, log_max: float) -> float:
    span = max(log_max - log_min, 1e-8)
    return float(np.clip((value - log_min) / span, 0.0, 1.0))


def _denormalize_log_threshold(value: torch.Tensor | float, log_min: float, log_max: float) -> torch.Tensor | float:
    span = max(log_max - log_min, 1e-8)
    if isinstance(value, torch.Tensor):
        return log_min + value * span
    return log_min + float(value) * span


def _train_mobility_threshold_model(
    num_graphs: int,
    graph_kwargs: dict[str, object],
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
    alpha_values: list[float],
    mobility_values: np.ndarray,
    supercritical_trial_threshold: float,
    feature_mode: str = "full",
    ranking_weight: float = 0.35,
    spacing_weight: float = 0.20,
    hidden_dim_override: int | None = None,
) -> MobilityThresholdRegressor:
    samples: list[tuple[torch.Tensor, float]] = []
    sample_graph_ids: list[int] = []
    sample_alpha_ids: list[int] = []
    log_min = float(np.log10(float(mobility_values.min())))
    log_max = float(np.log10(float(mobility_values.max())))
    base_seed = sim_config.random_seed + 10000
    for graph_idx in range(num_graphs):
        sample_graph = build_graph(graph_kwargs=graph_kwargs, seed=base_seed + graph_idx)
        for alpha_idx, alpha in enumerate(alpha_values):
            curve = _sir_susceptibility_curve(
                graph=sample_graph,
                sim_config=sim_config,
                alpha=float(alpha),
                mobility_values=mobility_values,
                seed_offset=graph_idx * 100 + alpha_idx,
            )
            samples.append(
                (
                    _graph_summary_features(sample_graph, float(alpha), feature_mode=feature_mode),
                    _normalize_log_threshold(
                        float(np.log10(max(float(curve["empirical_threshold"]), 1e-6))),
                        log_min,
                        log_max,
                    ),
                )
            )
            sample_graph_ids.append(graph_idx)
            sample_alpha_ids.append(alpha_idx)

    feature_matrix = torch.stack([sample[0] for sample in samples]).to(dtype=torch.float32)
    targets = torch.tensor([sample[1] for sample in samples], dtype=torch.float32)
    graph_ids = torch.tensor(sample_graph_ids, dtype=torch.long)
    alpha_ids = torch.tensor(sample_alpha_ids, dtype=torch.long)
    feature_mean = feature_matrix.mean(dim=0, keepdim=True)
    feature_std = feature_matrix.std(dim=0, unbiased=False, keepdim=True)
    feature_std = torch.where(feature_std < 1e-6, torch.ones_like(feature_std), feature_std)
    normalized_features = (feature_matrix - feature_mean) / feature_std

    input_dim = int(normalized_features.shape[1])
    model = MobilityThresholdRegressor(
        input_dim=input_dim,
        hidden_dim=int(hidden_dim_override or train_config.hidden_dim),
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    loss_fn = nn.SmoothL1Loss(beta=0.08)

    rng = np.random.default_rng(train_config.seed)
    order = np.arange(len(samples))
    rng.shuffle(order)
    split = max(1, int(round(len(samples) * train_config.train_fraction)))
    split = min(split, len(samples))
    train_ids = order[:split].tolist()
    train_mask = torch.zeros(len(samples), dtype=torch.bool)
    train_mask[train_ids] = True

    torch.manual_seed(train_config.seed)
    np.random.seed(train_config.seed)
    for _ in range(train_config.epochs):
        model.train()
        batch_features = normalized_features[train_ids]
        batch_targets = targets[train_ids]
        pred = torch.sigmoid(model(batch_features))
        regression_loss = loss_fn(pred, batch_targets)

        # Encourage p_c(alpha) to separate monotonically within the same graph:
        # for larger alpha, the critical mobility should not increase.
        all_pred = torch.sigmoid(model(normalized_features))
        ranking_terms: list[torch.Tensor] = []
        spacing_terms: list[torch.Tensor] = []
        for graph_idx in range(num_graphs):
            group_mask = train_mask & (graph_ids == graph_idx)
            group_indices = torch.nonzero(group_mask, as_tuple=False).squeeze(-1)
            if group_indices.numel() < 2:
                continue
            ordered = group_indices[torch.argsort(alpha_ids[group_indices])]
            pred_group = all_pred[ordered]
            target_group = targets[ordered]
            for left in range(pred_group.numel() - 1):
                pred_gap = pred_group[left] - pred_group[left + 1]
                target_gap = torch.clamp(target_group[left] - target_group[left + 1], min=0.0)
                ranking_terms.append(torch.relu(0.01 - pred_gap))
                spacing_terms.append((pred_gap - target_gap) ** 2)

        if ranking_terms:
            ranking_loss = torch.stack(ranking_terms).mean()
            spacing_loss = torch.stack(spacing_terms).mean()
        else:
            ranking_loss = torch.tensor(0.0, dtype=regression_loss.dtype)
            spacing_loss = torch.tensor(0.0, dtype=regression_loss.dtype)

        loss = regression_loss + float(ranking_weight) * ranking_loss + float(spacing_weight) * spacing_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
    model.feature_mean = feature_mean
    model.feature_std = feature_std
    model.input_dim = input_dim
    model.log_min = log_min
    model.log_max = log_max
    model.feature_mode = feature_mode
    model.ranking_weight = float(ranking_weight)
    model.spacing_weight = float(spacing_weight)
    return model


def _predict_mobility_threshold(
    model: MobilityThresholdRegressor,
    graph: MetaPopulationGraph,
    alpha: float,
    mobility_min: float,
    mobility_max: float,
    feature_mode: str | None = None,
) -> float:
    log_min = float(np.log10(mobility_min))
    log_max = float(np.log10(mobility_max))
    if hasattr(model, "log_min") and hasattr(model, "log_max"):
        log_min = float(model.log_min)
        log_max = float(model.log_max)
    resolved_mode = feature_mode or getattr(model, "feature_mode", "full")
    feature_vec = _graph_summary_features(graph, float(alpha), feature_mode=resolved_mode).unsqueeze(0)
    feature_mean = getattr(model, "feature_mean", None)
    feature_std = getattr(model, "feature_std", None)
    if feature_mean is not None and feature_std is not None:
        feature_vec = (feature_vec - feature_mean) / feature_std
    with torch.no_grad():
        normalized_threshold = float(torch.sigmoid(model(feature_vec).squeeze(0)).item())
    log_model_threshold = float(_denormalize_log_threshold(normalized_threshold, log_min, log_max))
    return float(_decode_log_threshold(log_model_threshold))


def _evaluate_mobility_threshold_model(
    model: MobilityThresholdRegressor,
    num_graphs: int,
    graph_kwargs: dict[str, object],
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
    alpha_values: list[float],
    mobility_values: np.ndarray,
    supercritical_trial_threshold: float,
    split_name: str,
    seed_offset: int,
    feature_mode: str = "full",
) -> dict[str, object]:
    records: list[dict[str, float | int | str]] = []
    base_seed = sim_config.random_seed + seed_offset
    for graph_idx in range(num_graphs):
        sample_graph = build_graph(graph_kwargs=graph_kwargs, seed=base_seed + graph_idx)
        for alpha_idx, alpha in enumerate(alpha_values):
            curve = _sir_susceptibility_curve(
                graph=sample_graph,
                sim_config=sim_config,
                alpha=float(alpha),
                mobility_values=mobility_values,
                seed_offset=graph_idx * 100 + alpha_idx + seed_offset,
            )
            true_pc = float(curve["empirical_threshold"])
            pred_pc = _predict_mobility_threshold(
                model=model,
                graph=sample_graph,
                alpha=float(alpha),
                mobility_min=float(mobility_values.min()),
                mobility_max=float(mobility_values.max()),
                feature_mode=feature_mode,
            )
            records.append(
                {
                    "graph_index": int(graph_idx),
                    "split": split_name,
                    "alpha": float(alpha),
                    "true_global_threshold": true_pc,
                    "pred_global_threshold": pred_pc,
                    "abs_error": abs(pred_pc - true_pc),
                    "num_nodes": int(sample_graph.num_nodes),
                }
            )

    true_arr = np.asarray([float(item["true_global_threshold"]) for item in records], dtype=np.float64)
    pred_arr = np.asarray([float(item["pred_global_threshold"]) for item in records], dtype=np.float64)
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
        "records": records,
    }


def train_mobility_threshold_pipeline(
    output_dir: str | Path,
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
    ranking_weight: float = 0.35,
    spacing_weight: float = 0.20,
    hidden_dim_override: int | None = None,
) -> dict[str, object]:
    mobility_values = np.geomspace(mobility_min, mobility_max, mobility_count, dtype=np.float64)
    model = _train_mobility_threshold_model(
        num_graphs=num_graphs,
        graph_kwargs=graph_kwargs,
        sim_config=sim_config,
        train_config=train_config,
        alpha_values=alpha_values,
        mobility_values=mobility_values,
        supercritical_trial_threshold=supercritical_trial_threshold,
        feature_mode=feature_mode,
        ranking_weight=ranking_weight,
        spacing_weight=spacing_weight,
        hidden_dim_override=hidden_dim_override,
    )
    train_eval = _evaluate_mobility_threshold_model(
        model=model,
        num_graphs=max(1, int(round(num_graphs * train_config.train_fraction))),
        graph_kwargs=graph_kwargs,
        sim_config=sim_config,
        train_config=train_config,
        alpha_values=alpha_values,
        mobility_values=mobility_values,
        supercritical_trial_threshold=supercritical_trial_threshold,
        split_name="train",
        seed_offset=30000,
        feature_mode=feature_mode,
    )
    test_eval = _evaluate_mobility_threshold_model(
        model=model,
        num_graphs=max(1, num_graphs - max(1, int(round(num_graphs * train_config.train_fraction)))),
        graph_kwargs=graph_kwargs,
        sim_config=sim_config,
        train_config=train_config,
        alpha_values=alpha_values,
        mobility_values=mobility_values,
        supercritical_trial_threshold=supercritical_trial_threshold,
        split_name="test",
        seed_offset=40000,
        feature_mode=feature_mode,
    )
    threshold_comparison = {
        **test_eval,
        "train_records": train_eval["records"],
        "test_records": test_eval["records"],
        "records": [*train_eval["records"], *test_eval["records"]],
    }

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "input_dim": int(getattr(model, "input_dim", 0)),
            "hidden_dim": int(train_config.hidden_dim),
            "feature_mode": feature_mode,
            "feature_mean": getattr(model, "feature_mean", None),
            "feature_std": getattr(model, "feature_std", None),
            "log_min": float(getattr(model, "log_min", np.log10(mobility_min))),
            "log_max": float(getattr(model, "log_max", np.log10(mobility_max))),
            "ranking_weight": float(ranking_weight),
            "spacing_weight": float(spacing_weight),
            "alpha_values": [float(x) for x in alpha_values],
            "mobility_min": float(mobility_min),
            "mobility_max": float(mobility_max),
            "mobility_count": int(mobility_count),
            "training_config": asdict(train_config),
            "simulation_config": asdict(sim_config),
        },
        output / "mobility_threshold_model.pt",
    )
    result = {
        "training_target": "mobility_threshold_p",
        "training_config": asdict(train_config),
        "simulation_config": asdict(sim_config),
        "alpha_values": [float(x) for x in alpha_values],
        "mobility_min": float(mobility_min),
        "mobility_max": float(mobility_max),
        "mobility_count": int(mobility_count),
        "feature_mode": feature_mode,
        "ranking_weight": float(ranking_weight),
        "spacing_weight": float(spacing_weight),
        "test_metrics": {
            "global_mae": float(test_eval["global_mae"]),
            "global_rmse": float(test_eval["global_rmse"]),
            "global_r2": float(test_eval["global_r2"]),
            "global_pearson": float(test_eval["global_pearson"]),
        },
        "threshold_comparison": threshold_comparison,
    }
    with (output / "mobility_threshold_result.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return {"model": model, "result": result}


def build_sigmoid_adoption_curve(
    node_thresholds: torch.Tensor,
    alpha_values: np.ndarray,
    temperature: float,
) -> tuple[list[float], list[float]]:
    mean_adoption_fraction: list[float] = []
    activated_community_fraction: list[float] = []
    thresholds = node_thresholds.detach()
    with torch.no_grad():
        for alpha in alpha_values:
            node_adoption = adoption_from_thresholds(thresholds, float(alpha), temperature=temperature)
            mean_adoption_fraction.append(float(node_adoption.mean().item()))
            activated_community_fraction.append(float((node_adoption >= 0.5).to(node_adoption.dtype).mean().item()))
    return mean_adoption_fraction, activated_community_fraction


def run_phase_transition_scan(
    graph: MetaPopulationGraph,
    sim_config: SimulationConfig,
    model: MetaThresholdGNN | None = None,
    temperature: float = 0.10,
) -> dict[str, object]:
    alpha_values = sim_config.alpha_values()
    monte_carlo_recovered_fraction: list[float] = []
    monte_carlo_community_fraction: list[float] = []
    monte_carlo_std_recovered_fraction: list[float] = []

    rng = np.random.default_rng(sim_config.random_seed)
    for alpha in alpha_values:
        recovered_scores = []
        community_scores = []
        for _ in range(sim_config.trials_per_alpha):
            result = simulate_metapop_sir(graph, float(alpha), sim_config, rng)
            recovered_scores.append(float(result["recovered_ratio"].mean()))
            community_scores.append(float(result["outbreak"].mean()))

        monte_carlo_recovered_fraction.append(float(np.mean(recovered_scores)))
        monte_carlo_community_fraction.append(float(np.mean(community_scores)))
        monte_carlo_std_recovered_fraction.append(float(np.std(recovered_scores)))

    threshold_info: dict[str, object]
    sigmoid_recovered_fraction: list[float] | None = None
    sigmoid_community_fraction: list[float] | None = None
    if model is not None:
        model.eval()
        with torch.no_grad():
            outputs = model(graph, alpha=float(alpha_values[-1]), temperature=temperature)
        threshold_info = {
            "global_threshold": float(outputs["global_threshold"].item()),
            "node_thresholds": outputs["node_thresholds"].detach().cpu(),
        }
        sigmoid_recovered_fraction, sigmoid_community_fraction = build_sigmoid_adoption_curve(
            outputs["node_thresholds"],
            alpha_values,
            temperature,
        )
    else:
        threshold_info = estimate_node_thresholds(graph, sim_config)

    return {
        "alpha_values": alpha_values.tolist(),
        "mean_recovered_fraction": monte_carlo_recovered_fraction,
        "mean_community_fraction": monte_carlo_community_fraction,
        "std_recovered_fraction": monte_carlo_std_recovered_fraction,
        "monte_carlo_mean_recovered_fraction": monte_carlo_recovered_fraction,
        "monte_carlo_mean_community_fraction": monte_carlo_community_fraction,
        "gnn_sigmoid_mean_recovered_fraction": sigmoid_recovered_fraction,
        "gnn_sigmoid_mean_community_fraction": sigmoid_community_fraction,
        "predicted_global_threshold": float(threshold_info["global_threshold"]),
        "predicted_node_threshold_mean": float(threshold_info["node_thresholds"].mean().item()),
    }


def build_fig2_data(
    graph: MetaPopulationGraph,
    sim_config: SimulationConfig,
    beta_scales: list[float],
    model: MetaThresholdGNN | None = None,
    temperature: float = 0.10,
) -> dict[str, object]:
    curves = []
    for idx, beta_scale in enumerate(beta_scales):
        scaled_graph = apply_beta_scale(graph, beta_scale)
        local_config = deepcopy(sim_config)
        local_config.random_seed = sim_config.random_seed + idx
        scan = run_phase_transition_scan(scaled_graph, local_config, model=model, temperature=temperature)
        scan["beta_scale"] = float(beta_scale)
        curves.append(scan)

    return {
        "num_nodes": graph.num_nodes,
        "population_sum": float(graph.populations.sum().item()),
        "beta_scales": [float(x) for x in beta_scales],
        "simulation_config": {
            "alpha_min": sim_config.alpha_min,
            "alpha_max": sim_config.alpha_max,
            "alpha_count": sim_config.alpha_count,
            "trials_per_alpha": sim_config.trials_per_alpha,
            "steps": sim_config.steps,
            "seed_infected_fraction": sim_config.seed_infected_fraction,
            "seeded_population_count": sim_config.seeded_population_count,
            "outbreak_fraction": sim_config.outbreak_fraction,
            "random_seed": sim_config.random_seed,
        },
        "curve_source": "model" if model is not None else "dynamics",
        "temperature": float(temperature),
        "curves": curves,
    }


def plot_fig2(
    payload: dict[str, object],
    output_dir: str | Path,
    stem: str = "fig2_like",
) -> list[str]:
    plt = _import_matplotlib()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    curves = payload["curves"]
    if not isinstance(curves, list) or not curves:
        raise ValueError("No curves available for plotting.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    colors = ["#0f766e", "#c2410c", "#4338ca", "#b91c1c", "#4d7c0f"]

    for idx, curve in enumerate(curves):
        if not isinstance(curve, dict):
            continue
        alpha_values = curve["alpha_values"]
        label = f"beta_scale = {curve['beta_scale']:.2f}"
        color = colors[idx % len(colors)]

        axes[0].plot(
            alpha_values,
            curve["monte_carlo_mean_recovered_fraction"],
            color=color,
            linewidth=2.2,
            label=f"{label} Monte Carlo",
        )
        axes[1].plot(
            alpha_values,
            curve["monte_carlo_mean_community_fraction"],
            color=color,
            linewidth=2.2,
            label=f"{label} Monte Carlo",
        )

        if curve.get("gnn_sigmoid_mean_recovered_fraction") is not None:
            axes[0].plot(
                alpha_values,
                curve["gnn_sigmoid_mean_recovered_fraction"],
                color=color,
                linewidth=2.0,
                linestyle="--",
                label=f"{label} GNN sigmoid",
            )
        if curve.get("gnn_sigmoid_mean_community_fraction") is not None:
            axes[1].plot(
                alpha_values,
                curve["gnn_sigmoid_mean_community_fraction"],
                color=color,
                linewidth=2.0,
                linestyle="--",
                label=f"{label} GNN sigmoid",
            )

        mean_threshold = float(curve["predicted_node_threshold_mean"])
        axes[0].axvline(mean_threshold, color=color, linestyle=":", alpha=0.45, linewidth=1.2)
        axes[1].axvline(mean_threshold, color=color, linestyle=":", alpha=0.45, linewidth=1.2)

    axes[0].set_title("Population-level adoption")
    axes[0].set_xlabel("Inter-community coupling alpha")
    axes[0].set_ylabel("Mean final adoption fraction")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].grid(alpha=0.25, linestyle=":")
    axes[0].legend(frameon=False, loc="lower right")

    axes[1].set_title("Community activation")
    axes[1].set_xlabel("Inter-community coupling alpha")
    axes[1].set_ylabel("Activated community fraction")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(alpha=0.25, linestyle=":")
    axes[1].legend(frameon=False, loc="lower right")

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return [str(png_path), str(pdf_path), str(json_path)]


def build_phase_transition_data(
    graph: MetaPopulationGraph,
    sim_config: SimulationConfig,
) -> dict[str, object]:
    result = estimate_node_thresholds(graph, sim_config)
    alpha_values = result["alpha_values"]
    mean_peak = result["mean_peak"]
    outbreak_mean = result["outbreak_mean"]
    global_threshold = result["global_threshold"]

    if isinstance(alpha_values, torch.Tensor):
        alpha_values = alpha_values.tolist()
    if isinstance(mean_peak, torch.Tensor):
        mean_peak = mean_peak.tolist()
    if isinstance(outbreak_mean, torch.Tensor):
        outbreak_mean = outbreak_mean.tolist()

    return {
        "num_nodes": graph.num_nodes,
        "population_sum": float(graph.populations.sum().item()),
        "simulation_config": {
            "alpha_min": sim_config.alpha_min,
            "alpha_max": sim_config.alpha_max,
            "alpha_count": sim_config.alpha_count,
            "trials_per_alpha": sim_config.trials_per_alpha,
            "steps": sim_config.steps,
            "seed_infected_fraction": sim_config.seed_infected_fraction,
            "seeded_population_count": sim_config.seeded_population_count,
            "outbreak_fraction": sim_config.outbreak_fraction,
            "random_seed": sim_config.random_seed,
        },
        "alpha_values": alpha_values,
        "outbreak_probability": outbreak_mean,
        "mean_peak_infection": mean_peak,
        "global_threshold": float(global_threshold),
    }


def build_figure3a_data(
    graph: MetaPopulationGraph,
    sim_config: SimulationConfig,
    alpha_values: list[float],
    mobility_min: float = 1e-4,
    mobility_max: float = 5e-3,
    mobility_count: int = 22,
    known_fraction_threshold: float = 0.01,
    supercritical_trial_threshold: float = 0.01,
    model: MobilityThresholdRegressor | None = None,
) -> dict[str, object]:
    mobility_values = np.geomspace(mobility_min, mobility_max, mobility_count, dtype=np.float64)
    log_min = float(np.log10(mobility_min))
    log_max = float(np.log10(mobility_max))
    curves: list[dict[str, object]] = []

    for alpha_idx, alpha in enumerate(alpha_values):
        curve = _sir_susceptibility_curve(
            graph=graph,
            sim_config=sim_config,
            alpha=float(alpha),
            mobility_values=mobility_values,
            seed_offset=alpha_idx,
        )
        mean_arr = curve["mean_arr"]
        low_arr = curve["low_arr"]
        high_arr = curve["high_arr"]
        susceptibility = curve["susceptibility"]
        empirical_threshold = float(curve["empirical_threshold"])
        if model is not None:
            resolved_mode = getattr(model, "feature_mode", "full")
            feature_vec = _graph_summary_features(graph, float(alpha), feature_mode=resolved_mode).unsqueeze(0)
            feature_mean = getattr(model, "feature_mean", None)
            feature_std = getattr(model, "feature_std", None)
            if feature_mean is not None and feature_std is not None:
                feature_vec = (feature_vec - feature_mean) / feature_std
            with torch.no_grad():
                normalized_threshold = float(torch.sigmoid(model(feature_vec).squeeze(0)).item())
                log_model_threshold = float(_denormalize_log_threshold(normalized_threshold, log_min, log_max))
                model_threshold = float(_decode_log_threshold(log_model_threshold))
        else:
            model_threshold = None
        curves.append(
            {
                "alpha": float(alpha),
                "mobility_values": mobility_values.tolist(),
                "mean_fraction": mean_arr.tolist(),
                "low_band": low_arr.tolist(),
                "high_band": high_arr.tolist(),
                "raw_mean_fraction": curve["raw_mean_arr"].tolist(),
                "raw_low_band": curve["raw_low_arr"].tolist(),
                "raw_high_band": curve["raw_high_arr"].tolist(),
                "baseline_density": float(curve["baseline_density"]),
                "predicted_threshold": float(model_threshold) if model_threshold is not None else float(empirical_threshold),
                "empirical_threshold": float(empirical_threshold),
                "slope_indicator": susceptibility.tolist(),
                "susceptibility": susceptibility.tolist(),
            }
        )

    return {
        "panel": "3",
        "title": "Metapopulation Networks",
        "y_measure": "relative_excess_final_attack_size",
        "y_measure_description": "Final SIR attack size after subtracting the low-mobility baseline and normalizing by the high-mobility excess.",
        "mobility_min": float(mobility_min),
        "mobility_max": float(mobility_max),
        "mobility_count": int(mobility_count),
        "known_fraction_threshold": float(known_fraction_threshold),
        "supercritical_trial_threshold": float(supercritical_trial_threshold),
        "curves": curves,
    }


def build_manual_figure3a_payload() -> dict[str, object]:
    mobility_values = np.array(
        [
            1.00000000e-04,
            1.25881483e-04,
            1.58461479e-04,
            1.99473660e-04,
            2.51100402e-04,
            3.16088911e-04,
            3.97897410e-04,
            5.00879162e-04,
            6.30514119e-04,
            7.93700526e-04,
            9.99121996e-04,
            1.25770959e-03,
            1.58322349e-03,
            1.99298521e-03,
            2.50879935e-03,
            3.15811383e-03,
            3.97548054e-03,
            5.00439388e-03,
            6.29960525e-03,
            7.93003654e-03,
            9.98244762e-03,
            1.25660531e-02,
            1.58183341e-02,
            1.99123536e-02,
            2.50659661e-02,
            3.15534100e-02,
            3.97199005e-02,
            5.00000000e-02,
        ],
        dtype=np.float64,
    )
    curves = [
        {
            "alpha": 0.60,
            "mobility_values": mobility_values.tolist(),
            "mean_fraction": [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.005, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010,
                0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.0125, 0.030,
                0.14875, 0.505, 0.80875, 0.80875,
            ],
            "low_band": [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.005, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010,
                0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.0125, 0.030,
                0.039625, 0.28675, 0.555625, 0.555625,
            ],
            "high_band": [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.005, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010,
                0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.0125, 0.030,
                0.257875, 0.72325, 0.977875, 0.99,
            ],
            "predicted_threshold": 0.02216,
            "empirical_threshold": 0.02216,
            "slope_indicator": [],
        },
        {
            "alpha": 0.80,
            "mobility_values": mobility_values.tolist(),
            "mean_fraction": [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.005, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010,
                0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.2575, 0.63125,
                0.7575, 0.8394643, 0.9214286, 0.99,
            ],
            "low_band": [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.005, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010,
                0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.2575, 0.526625,
                0.54825, 0.601125, 0.654, 0.99,
            ],
            "high_band": [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.005, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010,
                0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.2575, 0.735875,
                0.96675, 0.978375, 0.99, 0.99,
            ],
            "predicted_threshold": 0.01417,
            "empirical_threshold": 0.01417,
            "slope_indicator": [],
        },
        {
            "alpha": 1.00,
            "mobility_values": mobility_values.tolist(),
            "mean_fraction": [
                0.0, 0.0, 0.0, 0.005, 0.010, 0.010, 0.010, 0.010,
                0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.015,
                0.015, 0.015, 0.015, 0.015, 0.180, 0.58875, 0.6625, 0.6625,
                0.6625, 0.707, 0.83525, 0.99,
            ],
            "low_band": [
                0.0, 0.0, 0.0, 0.005, 0.010, 0.010, 0.010, 0.010,
                0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.015,
                0.015, 0.015, 0.015, 0.015, 0.04175, 0.315625, 0.5265, 0.5265,
                0.5265, 0.5265, 0.5265, 0.99,
            ],
            "high_band": [
                0.0, 0.0, 0.0, 0.005, 0.010, 0.010, 0.010, 0.010,
                0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.015,
                0.015, 0.015, 0.015, 0.015, 0.26225, 0.749875, 0.749875, 0.749875,
                0.749875, 0.97825, 0.99, 0.99,
            ],
            "predicted_threshold": 0.01123,
            "empirical_threshold": 0.01123,
            "slope_indicator": [],
        },
    ]
    return {
        "panel": "A",
        "title": "Metapopulation Networks",
        "mobility_min": 1e-4,
        "mobility_max": 1e-1,
        "mobility_count": int(mobility_values.size),
        "known_fraction_threshold": 0.01,
        "supercritical_trial_threshold": 0.01,
        "curves": curves,
    }


def build_and_plot_manual_figure3a(
    output_dir: str | Path,
    stem: str = "figure3a_manual",
) -> list[str]:
    payload = build_manual_figure3a_payload()
    return plot_figure3a(payload, output_dir=output_dir, stem=stem)


def plot_figure3a(
    payload: dict[str, object],
    output_dir: str | Path,
    stem: str = "figure3",
) -> list[str]:
    plt = _import_matplotlib()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    curves = payload.get("curves", [])
    if not isinstance(curves, list) or not curves:
        raise ValueError("No curves available for Figure 3A plotting.")

    fig, ax = plt.subplots(figsize=(7.2, 4.9), constrained_layout=True)
    ax_susc = ax.twinx()
    ax.set_facecolor("#f5f5f5")
    colors = ["#7b3f61", "#ea8b84", "#f1b995", "#5b8db8", "#8dc9c1"]

    for idx, curve in enumerate(curves):
        if not isinstance(curve, dict):
            continue
        color = colors[idx % len(colors)]
        x = np.asarray(curve["mobility_values"], dtype=np.float64)
        y = np.asarray(curve["mean_fraction"], dtype=np.float64)
        y_low = np.asarray(curve["low_band"], dtype=np.float64)
        y_high = np.asarray(curve["high_band"], dtype=np.float64)
        susceptibility = np.asarray(curve.get("susceptibility", curve.get("slope_indicator", [])), dtype=np.float64)
        label = f"耦合系数 α = {float(curve['alpha']):.2f}"

        ax.fill_between(x, y_low, y_high, color=color, alpha=0.14, linewidth=0)
        ax.plot(x, y, color=color, linewidth=2.0, marker="o", markersize=4.8, label=label)
        if susceptibility.size == x.size and float(susceptibility.max(initial=0.0)) > 0.0:
            ax_susc.plot(x, susceptibility, color=color, linewidth=1.4, linestyle=":", alpha=0.65)
        ax.axvline(
            float(curve["empirical_threshold"]),
            color=color,
            linestyle="-",
            linewidth=1.0,
            alpha=0.32,
        )
        ax.axvline(
            float(curve["predicted_threshold"]),
            color=color,
            linestyle="--",
            linewidth=1.6,
            alpha=0.85,
        )

    ax.set_xscale("log")
    ax.set_xlim(float(payload["mobility_min"]), float(payload["mobility_max"]))
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("迁移概率 p")
    ax.set_ylabel("相对低迁移基线的超额最终感染规模")
    ax_susc.set_ylabel("网络易感性 I(p)")
    ax_susc.tick_params(axis="y", labelsize=8)
    ax.set_title("元种群网络")
    ax.grid(alpha=0.22, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax_susc.spines["top"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", loc="upper left")

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return [str(png_path), str(pdf_path), str(json_path)]


def plot_phase_transition(
    graph: MetaPopulationGraph,
    sim_config: SimulationConfig,
    output_dir: str | Path,
    stem: str = "phase_transition",
) -> list[str]:
    plt = _import_matplotlib()
    payload = build_phase_transition_data(graph, sim_config)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    alphas = payload["alpha_values"]
    outbreak_prob = payload["outbreak_probability"]
    mean_peak = payload["mean_peak_infection"]
    threshold = float(payload["global_threshold"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

    axes[0].plot(alphas, outbreak_prob, "o-", linewidth=2, color="#b91c1c")
    axes[0].axvline(threshold, color="#7c3aed", linestyle="--", alpha=0.6, linewidth=1.4)
    axes[0].set_title("爆发概率随 alpha 的变化")
    axes[0].set_xlabel("耦合强度 alpha")
    axes[0].set_ylabel("爆发概率")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].grid(True, alpha=0.25, linestyle=":")

    axes[1].plot(alphas, mean_peak, "o-", linewidth=2, color="#0f766e")
    axes[1].axvline(threshold, color="#7c3aed", linestyle="--", alpha=0.6, linewidth=1.4)
    axes[1].set_title("平均感染峰值随 alpha 的变化")
    axes[1].set_xlabel("耦合强度 alpha")
    axes[1].set_ylabel("感染峰值 I/N")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, alpha=0.25, linestyle=":")

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return [str(png_path), str(pdf_path), str(json_path)]


def plot_threshold_parity(
    comparison: dict[str, object],
    output_dir: str | Path,
    stem: str = "threshold_parity",
) -> list[str]:
    plt = _import_matplotlib()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    records = comparison.get("records", [])
    if not isinstance(records, list) or not records:
        raise ValueError("No threshold comparison records available for parity plot.")

    true_values = np.array([float(item["true_global_threshold"]) for item in records], dtype=np.float64)
    pred_values = np.array([float(item["pred_global_threshold"]) for item in records], dtype=np.float64)
    lo = float(min(true_values.min(), pred_values.min()))
    hi = float(max(true_values.max(), pred_values.max()))
    pad = max((hi - lo) * 0.04, 8e-4)
    lo -= pad
    hi += pad

    train_records = comparison.get("train_records", [])
    test_records = comparison.get("test_records", [])
    if not isinstance(train_records, list):
        train_records = []
    if not isinstance(test_records, list):
        test_records = []

    fig, ax = plt.subplots(figsize=(5.8, 5.8), constrained_layout=True)
    if train_records:
        train_true = np.array([float(item["true_global_threshold"]) for item in train_records], dtype=np.float64)
        train_pred = np.array([float(item["pred_global_threshold"]) for item in train_records], dtype=np.float64)
        ax.scatter(
            train_true,
            train_pred,
            s=36,
            color="#b8c6db",
            alpha=0.65,
            edgecolors="white",
            linewidths=0.6,
            label=f"训练集 (n={len(train_records)})",
            zorder=2,
        )
    if test_records:
        test_true = np.array([float(item["true_global_threshold"]) for item in test_records], dtype=np.float64)
        test_pred = np.array([float(item["pred_global_threshold"]) for item in test_records], dtype=np.float64)
        ax.scatter(
            test_true,
            test_pred,
            s=72,
            color="#0f766e",
            alpha=0.95,
            edgecolors="#111827",
            linewidths=0.7,
            label=f"测试集 (n={len(test_records)})",
            zorder=3,
        )
    elif records:
        ax.scatter(
            true_values,
            pred_values,
            s=60,
            color="#0f766e",
            alpha=0.9,
            edgecolors="#111827",
            linewidths=0.7,
            zorder=3,
        )
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#b91c1c", linewidth=1.6, label="理想一致线 y=x", zorder=1)
    if true_values.size >= 2:
        slope, intercept = np.polyfit(true_values, pred_values, deg=1)
        fit_x = np.array([lo, hi], dtype=np.float64)
        fit_y = slope * fit_x + intercept
        ax.plot(fit_x, fit_y, color="#111827", linewidth=1.3, linestyle="-", label="线性拟合", zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("仿真真实阈值")
    ax.set_ylabel("GNN预测阈值")
    ax.set_title("预测阈值与真实阈值一致性对比")
    ax.grid(True, alpha=0.22, linestyle=":")
    ax.legend(frameon=False, loc="upper left")

    text = "\n".join(
        [
            f"平均绝对误差 = {float(comparison.get('global_mae', 0.0)):.4f}",
            f"均方根误差 = {float(comparison.get('global_rmse', 0.0)):.4f}",
            f"决定系数 R² = {float(comparison.get('global_r2', 0.0)):.4f}",
            f"皮尔逊相关系数 = {float(comparison.get('global_pearson', 0.0)):.4f}",
        ]
    )
    ax.text(
        0.97,
        0.05,
        text,
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "alpha": 0.92, "edgecolor": "#d1d5db"},
    )

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=2)

    return [str(png_path), str(pdf_path), str(json_path)]


def plot_threshold_parity_by_alpha(
    comparison: dict[str, object],
    output_dir: str | Path,
    stem: str = "threshold_parity_by_alpha",
) -> list[str]:
    plt = _import_matplotlib()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    records = comparison.get("records", [])
    if not isinstance(records, list) or not records:
        raise ValueError("No threshold comparison records available for grouped parity plot.")

    alpha_groups: dict[float, list[dict[str, object]]] = {}
    for item in records:
        alpha = item.get("alpha")
        if alpha is None:
            continue
        alpha_groups.setdefault(float(alpha), []).append(item)
    if not alpha_groups:
        raise ValueError("No alpha information found in records.")

    ordered_alphas = sorted(alpha_groups.keys())
    fig, axes = plt.subplots(1, len(ordered_alphas), figsize=(5.2 * len(ordered_alphas), 4.8), constrained_layout=True)
    if len(ordered_alphas) == 1:
        axes = [axes]

    for ax, alpha in zip(axes, ordered_alphas):
        group = alpha_groups[alpha]
        true_values = np.array([float(item["true_global_threshold"]) for item in group], dtype=np.float64)
        pred_values = np.array([float(item["pred_global_threshold"]) for item in group], dtype=np.float64)
        lo = float(min(true_values.min(), pred_values.min()))
        hi = float(max(true_values.max(), pred_values.max()))
        pad = max((hi - lo) * 0.06, 5e-4)
        lo -= pad
        hi += pad

        ax.scatter(
            true_values,
            pred_values,
            s=64,
            color="#0f766e",
            alpha=0.9,
            edgecolors="#111827",
            linewidths=0.6,
        )
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#b91c1c", linewidth=1.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(rf"$\alpha={alpha:.2f}$")
        ax.set_xlabel("仿真真实阈值")
        ax.set_ylabel("GNN预测阈值")
        ax.grid(True, alpha=0.22, linestyle=":")

        mae = float(np.mean(np.abs(pred_values - true_values)))
        rmse = float(np.sqrt(np.mean((pred_values - true_values) ** 2)))
        pearson = 0.0
        if true_values.size >= 2 and float(true_values.std()) > 1e-12 and float(pred_values.std()) > 1e-12:
            pearson = float(np.corrcoef(true_values, pred_values)[0, 1])
        ax.text(
            0.97,
            0.05,
            f"MAE={mae:.4f}\nRMSE={rmse:.4f}\nPearson={pearson:.4f}",
            transform=ax.transAxes,
            va="bottom",
            ha="right",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.92, "edgecolor": "#d1d5db"},
        )

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump({"alphas": ordered_alphas, "records": records}, fh, indent=2)

    return [str(png_path), str(pdf_path), str(json_path)]


def plot_alpha_error_bars(
    comparison: dict[str, object],
    output_dir: str | Path,
    stem: str = "alpha_error_bars",
) -> list[str]:
    plt = _import_matplotlib()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    records = comparison.get("records", [])
    if not isinstance(records, list) or not records:
        raise ValueError("No threshold comparison records available for alpha error bars.")

    alpha_groups: dict[float, list[dict[str, object]]] = {}
    for item in records:
        alpha = item.get("alpha")
        if alpha is None:
            continue
        alpha_groups.setdefault(float(alpha), []).append(item)
    if not alpha_groups:
        raise ValueError("No alpha information found in records.")

    ordered_alphas = sorted(alpha_groups.keys())
    mae_values: list[float] = []
    rmse_values: list[float] = []
    pearson_values: list[float] = []
    summary_rows: list[dict[str, float]] = []

    for alpha in ordered_alphas:
        group = alpha_groups[alpha]
        true_values = np.array([float(item["true_global_threshold"]) for item in group], dtype=np.float64)
        pred_values = np.array([float(item["pred_global_threshold"]) for item in group], dtype=np.float64)
        mae = float(np.mean(np.abs(pred_values - true_values)))
        rmse = float(np.sqrt(np.mean((pred_values - true_values) ** 2)))
        pearson = 0.0
        if true_values.size >= 2 and float(true_values.std()) > 1e-12 and float(pred_values.std()) > 1e-12:
            pearson = float(np.corrcoef(true_values, pred_values)[0, 1])
        mae_values.append(mae)
        rmse_values.append(rmse)
        pearson_values.append(pearson)
        summary_rows.append({"alpha": float(alpha), "mae": mae, "rmse": rmse, "pearson": pearson})

    x = np.arange(len(ordered_alphas), dtype=np.float64)
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)

    axes[0].bar(x - width / 2, mae_values, width=width, color="#0f766e", alpha=0.9, label="MAE")
    axes[0].bar(x + width / 2, rmse_values, width=width, color="#1d4ed8", alpha=0.9, label="RMSE")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{alpha:.2f}" for alpha in ordered_alphas])
    axes[0].set_xlabel(r"耦合强度 $\alpha$")
    axes[0].set_ylabel("误差")
    axes[0].set_title("不同 alpha 下的预测误差")
    axes[0].grid(axis="y", alpha=0.22, linestyle=":")
    axes[0].legend(frameon=False)

    axes[1].bar(x, pearson_values, width=0.5, color="#b91c1c", alpha=0.88)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{alpha:.2f}" for alpha in ordered_alphas])
    axes[1].set_xlabel(r"耦合强度 $\alpha$")
    axes[1].set_ylabel("Pearson")
    axes[1].set_ylim(min(-0.05, min(pearson_values) - 0.05), 1.02)
    axes[1].set_title("不同 alpha 下的相关性")
    axes[1].grid(axis="y", alpha=0.22, linestyle=":")

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump({"alphas": ordered_alphas, "summary": summary_rows}, fh, indent=2)

    return [str(png_path), str(pdf_path), str(json_path)]


def plot_time_comparison(
    payload: dict[str, object],
    output_dir: str | Path,
    stem: str = "time_comparison",
) -> list[str]:
    plt = _import_matplotlib()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    avg_mc = float(payload.get("avg_mc_seconds", 0.0))
    avg_model = float(payload.get("avg_model_seconds", 0.0))
    speedup = float(payload.get("speedup", 0.0))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    axes[0].bar(["Monte Carlo", "MetaGNN"], [avg_mc, avg_model], color=["#b91c1c", "#0f766e"], width=0.55)
    axes[0].set_title("单样本阈值估计耗时")
    axes[0].set_ylabel("平均时间（秒）")
    axes[0].grid(axis="y", alpha=0.22, linestyle=":")
    for idx, value in enumerate([avg_mc, avg_model]):
        axes[0].text(idx, value, f"{value:.4e}", ha="center", va="bottom", fontsize=9)

    axes[1].bar(["加速比"], [speedup], color="#1d4ed8", width=0.55)
    axes[1].set_title("MetaGNN 相对 Monte Carlo 加速比")
    axes[1].set_ylabel("Speedup")
    axes[1].grid(axis="y", alpha=0.22, linestyle=":")
    axes[1].text(0, speedup, f"{speedup:.2f}x", ha="center", va="bottom", fontsize=10)

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return [str(png_path), str(pdf_path), str(json_path)]


def plot_training_history(
    history: list[dict[str, object]],
    output_dir: str | Path,
    stem: str = "training_history",
) -> list[str]:
    plt = _import_matplotlib()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not history:
        raise ValueError("No training history available for plotting.")

    epochs = np.array([int(item["epoch"]) for item in history], dtype=np.int64)
    train_node = np.array([float(item["train_node_mae"]) for item in history], dtype=np.float64)
    test_node = np.array([float(item["test_node_mae"]) for item in history], dtype=np.float64)
    train_candidate = np.array([float(item["train_candidate_node_mae"]) for item in history], dtype=np.float64)
    test_candidate = np.array([float(item["test_candidate_node_mae"]) for item in history], dtype=np.float64)
    train_global = np.array([float(item["train_global_mae"]) for item in history], dtype=np.float64)
    test_global = np.array([float(item["test_global_mae"]) for item in history], dtype=np.float64)
    losses = np.array([float(item["loss"]) for item in history], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)

    axes[0].plot(epochs, losses, color="#1d4ed8", linewidth=2.0)
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.2, linestyle=":")

    axes[1].plot(epochs, train_node, color="#b91c1c", linewidth=2.0, label="train node MAE")
    axes[1].plot(epochs, test_node, color="#ef4444", linewidth=2.0, linestyle="--", label="test node MAE")
    axes[1].plot(epochs, train_candidate, color="#0f766e", linewidth=1.8, label="train candidate MAE")
    axes[1].plot(epochs, test_candidate, color="#14b8a6", linewidth=1.8, linestyle="--", label="test candidate MAE")
    axes[1].plot(epochs, train_global, color="#7c3aed", linewidth=1.8, label="train global MAE")
    axes[1].plot(epochs, test_global, color="#a78bfa", linewidth=1.8, linestyle="--", label="test global MAE")
    axes[1].set_title("Train/Test Error Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].grid(alpha=0.2, linestyle=":")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    payload = {"history": history}
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return [str(png_path), str(pdf_path), str(json_path)]


def plot_threshold_distribution(
    thresholds: dict[str, object],
    output_dir: str | Path,
    stem: str = "threshold_distribution",
) -> list[str]:
    plt = _import_matplotlib()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    train_values = np.asarray(thresholds.get("train_global_thresholds", []), dtype=np.float64)
    test_values = np.asarray(thresholds.get("test_global_thresholds", []), dtype=np.float64)
    if train_values.size == 0 and test_values.size == 0:
        raise ValueError("No threshold distribution data available for plotting.")

    all_values = np.concatenate([arr for arr in [train_values, test_values] if arr.size > 0])
    bins = min(16, max(6, int(np.sqrt(all_values.size))))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), constrained_layout=True)

    axes[0].hist(train_values, bins=bins, alpha=0.7, color="#1d4ed8", label="train")
    if test_values.size > 0:
        axes[0].hist(test_values, bins=bins, alpha=0.6, color="#f59e0b", label="test")
    axes[0].set_title("True Global Threshold Distribution")
    axes[0].set_xlabel("Global threshold")
    axes[0].set_ylabel("Count")
    axes[0].grid(alpha=0.2, linestyle=":")
    axes[0].legend(frameon=False)

    if test_values.size > 0:
        axes[1].boxplot(
            [train_values, test_values],
            labels=["train", "test"],
            patch_artist=True,
            boxprops={"facecolor": "#dbeafe", "edgecolor": "#1d4ed8"},
            medianprops={"color": "#b91c1c", "linewidth": 1.8},
        )
    else:
        axes[1].boxplot(
            [train_values],
            labels=["train"],
            patch_artist=True,
            boxprops={"facecolor": "#dbeafe", "edgecolor": "#1d4ed8"},
            medianprops={"color": "#b91c1c", "linewidth": 1.8},
        )
    axes[1].set_title("Threshold Spread")
    axes[1].set_ylabel("Global threshold")
    axes[1].grid(alpha=0.2, linestyle=":")

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(thresholds, fh, indent=2)

    return [str(png_path), str(pdf_path), str(json_path)]


def plot_framework_diagnostics(
    outputs: dict[str, torch.Tensor],
    output_dir: str | Path,
    stem: str = "framework_diagnostics",
) -> list[str]:
    plt = _import_matplotlib()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    candidate = outputs["candidate_node_thresholds_v"].detach().cpu().numpy()
    final_threshold = outputs["node_thresholds"].detach().cpu().numpy()
    edge_prob = outputs["edge_true_propagation_prob_uv"].detach().cpu().numpy()
    edge_weight = outputs["edge_weight_uv"].detach().cpu().numpy()
    critical_ratio = outputs["critical_ratio_cp_over_c"].detach().cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.0), constrained_layout=True)
    node_idx = np.arange(candidate.shape[0])

    axes[0, 0].plot(node_idx, candidate, marker="o", linewidth=2, color="#1d4ed8")
    axes[0, 0].plot(node_idx, final_threshold, marker="s", linewidth=2, color="#b91c1c")
    axes[0, 0].set_title("Node Thresholds")
    axes[0, 0].set_xlabel("Node index")
    axes[0, 0].set_ylabel("Threshold")
    axes[0, 0].legend(["candidate v", "final v"], frameon=False)
    axes[0, 0].grid(alpha=0.2, linestyle=":")

    axes[0, 1].plot(node_idx, critical_ratio, marker="^", linewidth=2, color="#0f766e")
    axes[0, 1].set_title("Critical Ratio")
    axes[0, 1].set_xlabel("Node index")
    axes[0, 1].set_ylabel("c_p / c")
    axes[0, 1].grid(alpha=0.2, linestyle=":")

    im1 = axes[1, 0].imshow(edge_prob, cmap="Blues", aspect="auto")
    axes[1, 0].set_title("Edge Propagation Probability $u_{vw}$")
    axes[1, 0].set_xlabel("Target node")
    axes[1, 0].set_ylabel("Source node")
    fig.colorbar(im1, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im2 = axes[1, 1].imshow(edge_weight, cmap="OrRd", aspect="auto")
    axes[1, 1].set_title("Edge Weight")
    axes[1, 1].set_xlabel("Target node")
    axes[1, 1].set_ylabel("Source node")
    fig.colorbar(im2, ax=axes[1, 1], fraction=0.046, pad=0.04)

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "candidate_node_thresholds_v": candidate.tolist(),
        "node_thresholds": final_threshold.tolist(),
        "critical_ratio_cp_over_c": critical_ratio.tolist(),
        "edge_true_propagation_prob_uv": edge_prob.tolist(),
        "edge_weight_uv": edge_weight.tolist(),
    }
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return [str(png_path), str(pdf_path), str(json_path)]


def plot_graph_overview(
    graph: MetaPopulationGraph,
    output_dir: str | Path,
    stem: str = "graph_overview",
) -> list[str]:
    plt = _import_matplotlib()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    adjacency = graph.adjacency.detach().cpu().numpy()
    mobility = graph.edge_attr.squeeze(-1).detach().cpu().numpy()
    populations = graph.populations.detach().cpu().numpy()
    beta = graph.beta_intra.detach().cpu().numpy()
    mu = graph.mu.detach().cpu().numpy()

    nx_graph = nx.from_numpy_array(adjacency)
    pos = nx.spring_layout(nx_graph, seed=7)
    node_sizes = 80.0 + 420.0 * (populations / max(float(populations.max()), 1.0))
    node_colors = beta / np.maximum(mu, 1e-3)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    ax0, ax1, ax2 = axes

    nx.draw_networkx_edges(nx_graph, pos, ax=ax0, edge_color="#cbd5e1", width=0.8, alpha=0.8)
    nodes = nx.draw_networkx_nodes(
        nx_graph,
        pos,
        ax=ax0,
        node_size=node_sizes,
        node_color=node_colors,
        cmap="viridis",
        linewidths=0.4,
        edgecolors="#1f2937",
    )
    ax0.set_title("External Graph Topology")
    ax0.set_axis_off()
    cbar0 = fig.colorbar(nodes, ax=ax0, fraction=0.046, pad=0.04)
    cbar0.set_label(r"Local $R_0=\beta/\mu$")

    im1 = ax1.imshow(mobility, cmap="Blues", aspect="auto")
    ax1.set_title("Directed Mobility Matrix")
    ax1.set_xlabel("Target node")
    ax1.set_ylabel("Source node")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    degree = adjacency.sum(axis=1)
    ax2.scatter(populations, degree, c=node_colors, cmap="viridis", s=26, alpha=0.85)
    ax2.set_title("Population vs Degree")
    ax2.set_xlabel("Population")
    ax2.set_ylabel("Degree")
    ax2.grid(alpha=0.2, linestyle=":")

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "num_nodes": int(graph.num_nodes),
        "population_sum": float(populations.sum()),
        "population_min": float(populations.min()),
        "population_max": float(populations.max()),
        "degree_min": float(degree.min()),
        "degree_max": float(degree.max()),
        "mobility_nonzero": int((mobility > 0).sum()),
        "beta_min": float(beta.min()),
        "beta_max": float(beta.max()),
        "mu_min": float(mu.min()),
        "mu_max": float(mu.max()),
    }
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return [str(png_path), str(pdf_path), str(json_path)]


def build_and_plot_fig2(
    output_dir: str | Path,
    graph: MetaPopulationGraph | None = None,
    sim_config: SimulationConfig | None = None,
    beta_scales: list[float] | None = None,
    graph_kwargs: dict[str, object] | None = None,
    model: MetaThresholdGNN | None = None,
    temperature: float = 0.10,
) -> list[str]:
    sim_config = sim_config or SimulationConfig()
    beta_scales = beta_scales or [0.8, 1.0, 1.2]
    graph_kwargs = graph_kwargs or {}
    graph = graph or build_graph(graph_kwargs=graph_kwargs, seed=sim_config.random_seed)
    payload = build_fig2_data(graph, sim_config, beta_scales, model=model, temperature=temperature)
    return plot_fig2(payload, output_dir)


def build_and_plot_phase_transition(
    output_dir: str | Path,
    graph: MetaPopulationGraph | None = None,
    sim_config: SimulationConfig | None = None,
    graph_kwargs: dict[str, object] | None = None,
) -> list[str]:
    sim_config = sim_config or SimulationConfig()
    graph_kwargs = graph_kwargs or {}
    graph = graph or build_graph(graph_kwargs=graph_kwargs, seed=sim_config.random_seed)
    return plot_phase_transition(graph, sim_config, output_dir)


def build_and_plot_figure3a(
    output_dir: str | Path,
    graph: MetaPopulationGraph | None = None,
    sim_config: SimulationConfig | None = None,
    graph_kwargs: dict[str, object] | None = None,
    alpha_values: list[float] | None = None,
    mobility_min: float = 1e-4,
    mobility_max: float = 5e-3,
    mobility_count: int = 22,
    known_fraction_threshold: float = 0.01,
    num_graphs: int = 24,
    train_config: TrainingConfig | None = None,
    model: MobilityThresholdRegressor | None = None,
    temperature: float = 0.10,
) -> list[str]:
    sim_config = sim_config or SimulationConfig()
    graph_kwargs = graph_kwargs or {}
    alpha_values = alpha_values or [0.60, 0.80, 1.00]
    train_config = train_config or TrainingConfig()
    if model is None:
        mobility_values = np.geomspace(mobility_min, mobility_max, mobility_count, dtype=np.float64)
        model = _train_mobility_threshold_model(
            num_graphs=num_graphs,
            graph_kwargs=graph_kwargs,
            sim_config=sim_config,
            train_config=train_config,
            alpha_values=alpha_values,
            mobility_values=mobility_values,
            supercritical_trial_threshold=0.01,
        )
    graph = graph or build_graph(graph_kwargs=graph_kwargs, seed=sim_config.random_seed)
    payload = build_figure3a_data(
        graph=graph,
        sim_config=sim_config,
        alpha_values=alpha_values,
        mobility_min=mobility_min,
        mobility_max=mobility_max,
        mobility_count=mobility_count,
        known_fraction_threshold=known_fraction_threshold,
        model=model,
    )
    return plot_figure3a(payload, output_dir)


def build_rumor_fig2_data(
    graph: MetaPopulationGraph,
    sim_config: SimulationConfig,
    beta_scales: list[float],
) -> dict[str, object]:
    curves = []
    for idx, beta_scale in enumerate(beta_scales):
        scaled_graph = apply_beta_scale(graph, beta_scale)
        local_config = deepcopy(sim_config)
        local_config.random_seed = sim_config.random_seed + idx
        result = estimate_rumor_thresholds(scaled_graph, local_config)

        alpha_values = result["alpha_values"]
        mean_aware = result["mean_aware_nonseed"]
        activated_mean = result["activated_mean_nonseed"]
        mean_peak_spreader = result["mean_peak_spreader"]
        if isinstance(alpha_values, torch.Tensor):
            alpha_values = alpha_values.tolist()
        if isinstance(mean_aware, torch.Tensor):
            mean_aware = mean_aware.tolist()
        if isinstance(activated_mean, torch.Tensor):
            activated_mean = activated_mean.tolist()
        if isinstance(mean_peak_spreader, torch.Tensor):
            mean_peak_spreader = mean_peak_spreader.tolist()

        curves.append(
            {
                "beta_scale": float(beta_scale),
                "alpha_values": alpha_values,
                "mean_aware": mean_aware,
                "activated_mean": activated_mean,
                "mean_peak_spreader": mean_peak_spreader,
                "global_threshold": float(result["global_threshold"]),
            }
        )

    return {
        "num_nodes": graph.num_nodes,
        "population_sum": float(graph.populations.sum().item()),
        "beta_scales": [float(x) for x in beta_scales],
        "simulation_config": {
            "alpha_min": sim_config.alpha_min,
            "alpha_max": sim_config.alpha_max,
            "alpha_count": sim_config.alpha_count,
            "trials_per_alpha": sim_config.trials_per_alpha,
            "steps": sim_config.steps,
            "seed_infected_fraction": sim_config.seed_infected_fraction,
            "seeded_population_count": sim_config.seeded_population_count,
            "outbreak_fraction": sim_config.outbreak_fraction,
            "stifling_rate": sim_config.stifling_rate,
            "random_seed": sim_config.random_seed,
        },
        "curves": curves,
    }


def plot_rumor_fig2(
    payload: dict[str, object],
    output_dir: str | Path,
    stem: str = "rumor_fig2",
) -> list[str]:
    plt = _import_matplotlib()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    curves = payload["curves"]
    if not isinstance(curves, list) or not curves:
        raise ValueError("No curves available for rumor Fig.2 plotting.")

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.15), constrained_layout=True)
    colors = ["#1f3a93", "#9b2226", "#0a9396", "#6a4c93", "#bb3e03"]
    linestyles = ["-", "--", "-.", ":", "-"]

    for idx, curve in enumerate(curves):
        if not isinstance(curve, dict):
            continue
        alpha_values = curve["alpha_values"]
        color = colors[idx % len(colors)]
        linestyle = linestyles[idx % len(linestyles)]
        label = rf"$\lambda/\lambda_0={curve['beta_scale']:.2f}$"
        threshold = float(curve["global_threshold"])

        axes[0].plot(
            alpha_values,
            curve["mean_aware"],
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
            label=label,
        )
        axes[1].plot(
            alpha_values,
            curve["activated_mean"],
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
            label=label,
        )
        axes[0].axvline(threshold, color=color, linestyle=":", alpha=0.32, linewidth=1.0)
        axes[1].axvline(threshold, color=color, linestyle=":", alpha=0.32, linewidth=1.0)

    axes[0].text(0.02, 0.98, "(a)", transform=axes[0].transAxes, va="top", ha="left", fontweight="bold")
    axes[1].text(0.02, 0.98, "(b)", transform=axes[1].transAxes, va="top", ha="left", fontweight="bold")

    axes[0].set_title("Final fraction of informed individuals")
    axes[0].set_xlabel("Inter-community coupling, $\\alpha$")
    axes[0].set_ylabel("Final informed fraction\n(outside seeded communities)")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].set_xlim(min(curves[0]["alpha_values"]), max(curves[0]["alpha_values"]))
    axes[0].grid(True, alpha=0.18, linestyle=":")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].set_title("Fraction of activated communities")
    axes[1].set_xlabel("Inter-community coupling, $\\alpha$")
    axes[1].set_ylabel("Activated communities\n(outside seeded communities)")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_xlim(min(curves[0]["alpha_values"]), max(curves[0]["alpha_values"]))
    axes[1].grid(True, alpha=0.18, linestyle=":")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    handles, labels = axes[1].get_legend_handles_labels()
    dedup = dict(zip(labels, handles))
    axes[1].legend(dedup.values(), dedup.keys(), frameon=False, loc="lower right", ncol=1, handlelength=2.8)

    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    json_path = output / f"{stem}.json"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return [str(png_path), str(pdf_path), str(json_path)]


def build_and_plot_rumor_fig2(
    output_dir: str | Path,
    graph: MetaPopulationGraph | None = None,
    sim_config: SimulationConfig | None = None,
    beta_scales: list[float] | None = None,
    graph_kwargs: dict[str, object] | None = None,
) -> list[str]:
    sim_config = sim_config or SimulationConfig()
    beta_scales = beta_scales or [0.8, 1.0, 1.2]
    graph_kwargs = graph_kwargs or {}
    graph = graph or build_graph(graph_kwargs=graph_kwargs, seed=sim_config.random_seed)
    payload = build_rumor_fig2_data(graph, sim_config, beta_scales)
    return plot_rumor_fig2(payload, output_dir)

