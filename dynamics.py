from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import torch

from data import MetaPopulationGraph, build_graph


@dataclass
class SimulationConfig:
    alpha_min: float = 0.01
    alpha_max: float = 1.00
    alpha_count: int = 15
    trials_per_alpha: int = 24
    steps: int = 50
    seed_infected_fraction: float = 0.04
    seeded_population_count: int | None = None
    outbreak_fraction: float = 0.12
    stifling_rate: float = 0.35
    rumor_seed_spreaders: int = 1
    rumor_travel_scale: float = 4.0
    rumor_activation_fraction: float = 0.35
    rumor_contact_rate: float = 10.0
    rumor_ignition_spreaders: int = 3
    rumor_activation_gain: float = 18.0
    rumor_resistance_mean: float = 0.16
    rumor_resistance_std: float = 0.015
    random_seed: int = 42

    def alpha_values(self) -> np.ndarray:
        return np.linspace(self.alpha_min, self.alpha_max, self.alpha_count, dtype=np.float64)


def simulate_metapop_sir(
    graph: MetaPopulationGraph,
    alpha: float,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    populations = graph.populations.numpy().astype(np.int64)
    beta = graph.beta_intra.numpy()
    mu = graph.mu.numpy()
    mobility = graph.edge_attr.squeeze(-1).numpy()
    n = graph.num_nodes

    infected = np.zeros(n, dtype=np.int64)
    seed_count = config.seeded_population_count
    if seed_count is None:
        seed_nodes = np.arange(n)
    else:
        seed_count = max(1, min(int(seed_count), n))
        seed_nodes = rng.choice(n, size=seed_count, replace=False)
    seed_mask = np.zeros(n, dtype=bool)
    seed_mask[seed_nodes] = True

    infected_seed = np.maximum(1, np.round(populations * config.seed_infected_fraction).astype(np.int64))
    infected[seed_nodes] = infected_seed[seed_nodes]
    susceptible = populations - infected
    recovered = np.zeros(n, dtype=np.int64)
    peak = infected.copy()
    new_infection_history: list[np.ndarray] = []

    for _ in range(config.steps):
        infected_ratio = infected / np.maximum(populations, 1)
        local_force = beta * infected_ratio
        imported_force = alpha * mobility.dot(infected_ratio)
        infection_prob = 1.0 - np.exp(-(local_force + imported_force))
        infection_prob = np.clip(infection_prob, 0.0, 1.0)

        new_infections = rng.binomial(susceptible, infection_prob)
        recoveries = rng.binomial(infected, np.clip(mu, 0.0, 1.0))
        new_infection_history.append(new_infections / np.maximum(populations, 1))

        susceptible = susceptible - new_infections
        infected = infected + new_infections - recoveries
        recovered = recovered + recoveries
        peak = np.maximum(peak, infected)

        if infected.sum() == 0:
            break

    recovered_ratio = recovered / np.maximum(populations, 1)
    peak_ratio = peak / np.maximum(populations, 1)
    outbreak = (peak_ratio >= config.outbreak_fraction).astype(np.float32)
    if new_infection_history:
        new_infection_tensor = np.stack(new_infection_history)
    else:
        new_infection_tensor = np.zeros((0, n), dtype=np.float32)
    return {
        "peak_ratio": peak_ratio.astype(np.float32),
        "recovered_ratio": recovered_ratio.astype(np.float32),
        "outbreak": outbreak,
        "seed_mask": seed_mask,
        "new_infection_ratio_history": new_infection_tensor.astype(np.float32),
    }


def simulate_metapop_rumor(
    graph: MetaPopulationGraph,
    alpha: float,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    populations = graph.populations.numpy().astype(np.int64)
    beta = graph.beta_intra.numpy()
    mobility = graph.edge_attr.squeeze(-1).numpy()
    n = graph.num_nodes

    ignorant = populations.copy()
    spreader = np.zeros(n, dtype=np.int64)
    stifler = np.zeros(n, dtype=np.int64)

    seed_count = config.seeded_population_count
    if seed_count is None:
        seed_nodes = np.arange(n)
    else:
        seed_count = max(1, min(int(seed_count), n))
        seed_nodes = rng.choice(n, size=seed_count, replace=False)
    seed_mask = np.zeros(n, dtype=bool)
    seed_mask[seed_nodes] = True

    initial_spreaders = np.maximum(1, np.round(populations * config.seed_infected_fraction).astype(np.int64))
    spreader[seed_nodes] = np.minimum(config.rumor_seed_spreaders, ignorant[seed_nodes])
    ignorant[seed_nodes] -= spreader[seed_nodes]

    peak_spreader = spreader.copy()

    for _ in range(config.steps):
        spreader_ratio = spreader / np.maximum(populations, 1)
        aware_ratio = (spreader + stifler) / np.maximum(populations, 1)

        local_force = beta * config.rumor_contact_rate * spreader_ratio
        local_adoption_prob = 1.0 - np.exp(-local_force)
        local_adoption_prob = np.clip(local_adoption_prob, 0.0, 1.0)

        # A spreader becomes stifler after repeated contacts with informed nodes.
        stifling_prob = 1.0 - np.exp(-config.stifling_rate * aware_ratio)
        stifling_prob = np.clip(stifling_prob, 0.0, 1.0)

        local_new_spreaders = rng.binomial(ignorant, local_adoption_prob)

        # Inter-community spreading is modeled as rare imported spreaders that
        # can ignite a new community only when coupling is strong enough.
        imported_seed_rate = alpha * mobility.dot(spreader) * config.rumor_travel_scale
        imported_new_spreaders = rng.poisson(imported_seed_rate).astype(np.int64)
        remaining_ignorant = np.maximum(ignorant - local_new_spreaders, 0)
        imported_new_spreaders = np.minimum(imported_new_spreaders, remaining_ignorant)

        total_candidate_spreaders = local_new_spreaders + imported_new_spreaders

        # A non-seeded community ignites only after enough imported spreaders
        # accumulate; below that, rumor remains effectively local.
        ignition_threshold = max(int(config.rumor_ignition_spreaders), 1)
        ignite_mask = seed_mask | (total_candidate_spreaders >= ignition_threshold) | (spreader > 0)
        new_spreaders = np.where(ignite_mask, total_candidate_spreaders, 0)
        new_stiflers = rng.binomial(spreader, stifling_prob)

        ignorant = ignorant - new_spreaders
        spreader = spreader + new_spreaders - new_stiflers
        stifler = stifler + new_stiflers
        peak_spreader = np.maximum(peak_spreader, spreader)

        if spreader.sum() == 0:
            break

    final_aware_ratio = (spreader + stifler) / np.maximum(populations, 1)
    peak_spreader_ratio = peak_spreader / np.maximum(populations, 1)
    activation_fraction = float(config.rumor_activation_fraction)
    activated = (final_aware_ratio >= activation_fraction).astype(np.float32)
    return {
        "final_aware_ratio": final_aware_ratio.astype(np.float32),
        "peak_spreader_ratio": peak_spreader_ratio.astype(np.float32),
        "activated": activated,
        "seed_mask": seed_mask,
    }


def simulate_rumor_cascade(
    graph: MetaPopulationGraph,
    alpha: float,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    beta = graph.beta_intra.numpy()
    mu = graph.mu.numpy()
    mobility = graph.edge_attr.squeeze(-1).numpy()
    n = graph.num_nodes

    seed_count = config.seeded_population_count
    if seed_count is None:
        seed_nodes = np.arange(n)
    else:
        seed_count = max(1, min(int(seed_count), n))
        seed_nodes = rng.choice(n, size=seed_count, replace=False)
    seed_mask = np.zeros(n, dtype=bool)
    seed_mask[seed_nodes] = True

    # Community-level resistance controls whether imported rumor can ignite
    # a cascade. This produces a sharp local-to-global transition.
    resistance = rng.normal(config.rumor_resistance_mean, config.rumor_resistance_std, size=n)
    resistance = np.clip(resistance, 0.02, 0.95)

    local_strength = np.clip(beta / np.maximum(mu, 1e-3), 0.0, None)
    local_strength = local_strength / max(float(local_strength.max(initial=1.0)), 1.0)
    active = seed_mask.copy()
    active_fraction = np.zeros(n, dtype=np.float32)
    active_fraction[seed_mask] = np.clip(0.55 + 0.35 * local_strength[seed_mask], 0.0, 1.0)

    for _ in range(config.steps):
        active_float = active.astype(np.float32)
        imported_pressure = alpha * config.rumor_travel_scale * mobility.dot(active_float * active_fraction)
        # Keep local amplification weak so that low-mobility regimes remain
        # close to zero and cross-community imports dominate the transition.
        net_drive = imported_pressure + 0.05 * local_strength - resistance
        activation_prob = 1.0 / (1.0 + np.exp(-config.rumor_activation_gain * net_drive))
        activation_prob = np.clip(activation_prob, 0.0, 1.0)

        can_activate = ~active
        newly_active = can_activate & (rng.random(n) < activation_prob)
        if not newly_active.any():
            break

        active[newly_active] = True
        active_fraction[newly_active] = np.clip(0.55 + 0.35 * local_strength[newly_active], 0.0, 1.0)

    activated = active.astype(np.float32)
    active_fraction_nonseed = active_fraction.copy()
    active_fraction_nonseed[seed_mask] = 0.0
    activated_nonseed = activated.copy()
    activated_nonseed[seed_mask] = 0.0
    return {
        "final_aware_ratio": active_fraction.astype(np.float32),
        "final_aware_ratio_nonseed": active_fraction_nonseed.astype(np.float32),
        "activated": activated,
        "activated_nonseed": activated_nonseed,
        "seed_mask": seed_mask,
    }


def estimate_node_thresholds(
    graph: MetaPopulationGraph,
    config: SimulationConfig,
) -> dict[str, torch.Tensor | float | list[dict[str, float]]]:
    rng = np.random.default_rng(config.random_seed)
    alpha_values = config.alpha_values()

    peak_records = []
    outbreak_records = []
    summary = []
    for alpha in alpha_values:
        trial_peaks = []
        trial_outbreaks = []
        for _ in range(config.trials_per_alpha):
            result = simulate_metapop_sir(graph, float(alpha), config, rng)
            trial_peaks.append(result["peak_ratio"])
            trial_outbreaks.append(result["outbreak"])

        peaks = np.stack(trial_peaks)
        outbreaks = np.stack(trial_outbreaks)
        peak_records.append(peaks)
        outbreak_records.append(outbreaks)
        summary.append(
            {
                "alpha": float(alpha),
                "mean_peak": float(peaks.mean()),
                "peak_std": float(peaks.std()),
                "mean_outbreak": float(outbreaks.mean()),
            }
        )

    peak_tensor = torch.tensor(np.stack(peak_records), dtype=torch.float32)
    outbreak_tensor = torch.tensor(np.stack(outbreak_records), dtype=torch.float32)
    mean_peak = peak_tensor.mean(dim=1)
    std_peak = peak_tensor.std(dim=1, unbiased=False)
    outbreak_mean = outbreak_tensor.mean(dim=1)

    # Use fluctuation near the transition while favoring alphas where the
    # outbreak probability is around 0.5.
    balance = 1.0 - (outbreak_mean - 0.5).abs() * 2.0
    indicator = std_peak * torch.clamp(balance, min=0.0)
    best_idx = indicator.argmax(dim=0)
    alpha_tensor = torch.tensor(alpha_values, dtype=torch.float32)
    node_thresholds = alpha_tensor[best_idx]
    global_threshold = float(node_thresholds.mean().item())

    return {
        "node_thresholds": node_thresholds,
        "global_threshold": global_threshold,
        "alpha_values": alpha_tensor,
        "indicator": indicator,
        "mean_peak": mean_peak,
        "outbreak_mean": outbreak_mean,
        "summary": summary,
    }


def estimate_rumor_thresholds(
    graph: MetaPopulationGraph,
    config: SimulationConfig,
) -> dict[str, torch.Tensor | float | list[dict[str, float]]]:
    rng = np.random.default_rng(config.random_seed)
    alpha_values = config.alpha_values()

    aware_records = []
    aware_nonseed_records = []
    activated_records = []
    activated_nonseed_records = []
    peak_records = []
    summary = []
    for alpha in alpha_values:
        trial_aware = []
        trial_aware_nonseed = []
        trial_activated = []
        trial_activated_nonseed = []
        trial_peak = []
        for _ in range(config.trials_per_alpha):
            result = simulate_rumor_cascade(graph, float(alpha), config, rng)
            trial_aware.append(result["final_aware_ratio"])
            trial_aware_nonseed.append(result["final_aware_ratio_nonseed"])
            trial_activated.append(result["activated"])
            trial_activated_nonseed.append(result["activated_nonseed"])
            trial_peak.append(result["final_aware_ratio"])

        aware = np.stack(trial_aware)
        aware_nonseed = np.stack(trial_aware_nonseed)
        activated = np.stack(trial_activated)
        activated_nonseed = np.stack(trial_activated_nonseed)
        peak = np.stack(trial_peak)
        aware_records.append(aware)
        aware_nonseed_records.append(aware_nonseed)
        activated_records.append(activated)
        activated_nonseed_records.append(activated_nonseed)
        peak_records.append(peak)
        summary.append(
            {
                "alpha": float(alpha),
                "mean_aware": float(aware.mean()),
                "mean_aware_nonseed": float(aware_nonseed.mean()),
                "aware_std": float(aware.std()),
                "mean_activated": float(activated.mean()),
                "mean_activated_nonseed": float(activated_nonseed.mean()),
            }
        )

    aware_tensor = torch.tensor(np.stack(aware_records), dtype=torch.float32)
    aware_nonseed_tensor = torch.tensor(np.stack(aware_nonseed_records), dtype=torch.float32)
    activated_tensor = torch.tensor(np.stack(activated_records), dtype=torch.float32)
    activated_nonseed_tensor = torch.tensor(np.stack(activated_nonseed_records), dtype=torch.float32)
    peak_tensor = torch.tensor(np.stack(peak_records), dtype=torch.float32)

    # Aggregate over both Monte Carlo trials and communities so each alpha
    # maps to a single observable, which is what the Fig. 2-style plots need.
    mean_aware = aware_tensor.mean(dim=(1, 2))
    mean_aware_nonseed = aware_nonseed_tensor.mean(dim=(1, 2))
    aware_std = aware_tensor.std(dim=1, unbiased=False).mean(dim=1)
    activated_mean = activated_tensor.mean(dim=(1, 2))
    activated_mean_nonseed = activated_nonseed_tensor.mean(dim=(1, 2))
    mean_peak_spreader = peak_tensor.mean(dim=(1, 2))

    balance = 1.0 - (activated_mean - 0.5).abs() * 2.0
    indicator = aware_std * torch.clamp(balance, min=0.0)
    best_idx = indicator.argmax(dim=0)
    alpha_tensor = torch.tensor(alpha_values, dtype=torch.float32)
    node_thresholds = alpha_tensor[best_idx]
    global_threshold = float(node_thresholds.mean().item())

    return {
        "node_thresholds": node_thresholds,
        "global_threshold": global_threshold,
        "alpha_values": alpha_tensor,
        "indicator": indicator,
        "mean_aware": mean_aware,
        "mean_aware_nonseed": mean_aware_nonseed,
        "activated_mean": activated_mean,
        "activated_mean_nonseed": activated_mean_nonseed,
        "mean_peak_spreader": mean_peak_spreader,
        "summary": summary,
    }


def build_dataset(
    num_graphs: int,
    graph_kwargs: dict[str, object] | None = None,
    sim_config: SimulationConfig | None = None,
) -> list[MetaPopulationGraph]:
    graph_kwargs = graph_kwargs or {}
    sim_config = sim_config or SimulationConfig()
    dataset: list[MetaPopulationGraph] = []
    base_seed = sim_config.random_seed

    for index in range(num_graphs):
        graph = build_graph(graph_kwargs=graph_kwargs, seed=base_seed + index)
        graph_sim_cfg = SimulationConfig(**asdict(sim_config))
        graph_sim_cfg.random_seed = base_seed + index
        threshold_info = estimate_node_thresholds(graph, graph_sim_cfg)
        graph.node_thresholds = threshold_info["node_thresholds"]  # type: ignore[assignment]
        graph.global_threshold = float(threshold_info["global_threshold"])
        dataset.append(graph)
    return dataset
