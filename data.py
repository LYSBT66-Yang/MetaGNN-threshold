from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import torch


@dataclass
class MetaPopulationGraph:
    adjacency: torch.Tensor
    edge_attr: torch.Tensor
    node_features: torch.Tensor
    populations: torch.Tensor
    beta_intra: torch.Tensor
    mu: torch.Tensor
    node_thresholds: torch.Tensor | None = None
    global_threshold: float | None = None

    @property
    def num_nodes(self) -> int:
        return int(self.adjacency.shape[0])


@dataclass
class ExternalNetworkTemplate:
    adjacency: np.ndarray
    mobility: np.ndarray
    populations: np.ndarray


def _build_edge_attr(
    graph: nx.Graph,
    rng: np.random.Generator,
    min_mobility: float,
    max_mobility: float,
) -> torch.Tensor:
    n = graph.number_of_nodes()
    edge_attr = torch.zeros((n, n, 1), dtype=torch.float32)
    for u, v in graph.edges():
        weight = float(rng.uniform(min_mobility, max_mobility))
        edge_attr[u, v, 0] = weight
        edge_attr[v, u, 0] = weight
    return edge_attr


def _resolve_single_file(root: Path, pattern: str) -> Path:
    matches = sorted(root.rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matching '{pattern}' was found under {root}.")
    return matches[0]


def _import_scipy_io():
    try:
        from scipy.io import loadmat
        from scipy.sparse import issparse
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "scipy is required to load external .mat networks. Install it in the active environment first."
        ) from exc
    return loadmat, issparse


def _to_dense_1d(value: object) -> np.ndarray:
    _, issparse = _import_scipy_io()
    if issparse(value):
        return np.asarray(value.toarray()).reshape(-1)
    return np.asarray(value).reshape(-1)


def load_external_network_template(
    data_dir: str | Path,
    population_column: int = 0,
    adj_pattern: str = "adj*.mat",
    popus_pattern: str = "popus*.mat",
    adjl_pattern: str = "adjL*.mat",
) -> ExternalNetworkTemplate:
    root = Path(data_dir)
    loadmat, issparse = _import_scipy_io()
    adj_path = _resolve_single_file(root, adj_pattern)
    popus_path = _resolve_single_file(root, popus_pattern)
    adjl_path = _resolve_single_file(root, adjl_pattern)

    adjacency_raw = loadmat(str(adj_path))["adj"]
    if issparse(adjacency_raw):
        adjacency = np.asarray(adjacency_raw.toarray(), dtype=np.float32)
    else:
        adjacency = np.asarray(adjacency_raw, dtype=np.float32)
    adjacency = (adjacency > 0).astype(np.float32)
    np.fill_diagonal(adjacency, 0.0)

    popus = np.asarray(loadmat(str(popus_path))["popus"], dtype=np.float64)
    if popus.ndim != 2:
        raise ValueError(f"Expected 'popus' to be a 2D matrix, got shape {popus.shape}.")
    if not (0 <= population_column < popus.shape[1]):
        raise ValueError(f"population_column={population_column} is out of bounds for popus shape {popus.shape}.")
    populations = np.asarray(np.maximum(popus[:, population_column], 1.0), dtype=np.float32)

    adjl = loadmat(str(adjl_path))["adjL"]
    if adjl.shape[0] != adjacency.shape[0]:
        raise ValueError("adjL row count does not match adjacency size.")

    mobility = np.zeros_like(adjacency, dtype=np.float32)
    for row_index in range(adjl.shape[0]):
        row = _to_dense_1d(adjl[row_index, 0]).astype(np.float64, copy=False)
        if row.size == 0:
            continue
        neighbor_count = int(round(float(row[0])))
        if neighbor_count <= 0:
            continue
        expected_size = 1 + 2 * neighbor_count
        if row.size < expected_size:
            raise ValueError(
                f"adjL row {row_index} is too short: expected at least {expected_size} values, got {row.size}."
            )
        neighbors = row[1 : 1 + neighbor_count].astype(np.int64) - 1
        rates = row[1 + neighbor_count : 1 + 2 * neighbor_count].astype(np.float32)
        valid = (neighbors >= 0) & (neighbors < adjacency.shape[0])
        mobility[row_index, neighbors[valid]] = rates[valid]

    mobility *= adjacency
    return ExternalNetworkTemplate(adjacency=adjacency, mobility=mobility, populations=populations)


def _build_node_features(
    graph: nx.Graph,
    populations: np.ndarray,
    beta_intra: np.ndarray,
    mu: np.ndarray,
    edge_attr: torch.Tensor,
) -> torch.Tensor:
    n = graph.number_of_nodes()
    degrees = np.array([graph.degree(i) for i in range(n)], dtype=np.float32)
    weighted_degree = edge_attr.squeeze(-1).sum(dim=1).numpy().astype(np.float32)
    population_norm = populations / max(float(populations.max()), 1.0)
    degrees_norm = degrees / max(float(degrees.max(initial=1.0)), 1.0)
    weighted_degree_norm = weighted_degree / max(float(weighted_degree.max(initial=1.0)), 1.0)
    local_r0 = beta_intra / np.maximum(mu, 1e-3)

    features = np.stack(
        [
            population_norm.astype(np.float32),
            beta_intra.astype(np.float32),
            mu.astype(np.float32),
            local_r0.astype(np.float32),
            degrees_norm.astype(np.float32),
            weighted_degree_norm.astype(np.float32),
        ],
        axis=1,
    )
    return torch.tensor(features, dtype=torch.float32)


def generate_metapop_graph(
    num_nodes: int = 12,
    edge_prob: float = 0.25,
    population_range: tuple[int, int] = (80, 300),
    beta_range: tuple[float, float] = (0.10, 0.42),
    mu_range: tuple[float, float] = (0.08, 0.25),
    mobility_range: tuple[float, float] = (0.03, 0.35),
    seed: int | None = None,
) -> MetaPopulationGraph:
    rng = np.random.default_rng(seed)
    graph = nx.fast_gnp_random_graph(num_nodes, edge_prob, seed=seed)

    if not nx.is_connected(graph):
        components = [sorted(component) for component in nx.connected_components(graph)]
        for left, right in zip(components[:-1], components[1:]):
            graph.add_edge(left[0], right[0])

    graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    populations = rng.integers(population_range[0], population_range[1] + 1, size=num_nodes)
    beta_intra = rng.uniform(beta_range[0], beta_range[1], size=num_nodes)
    mu = rng.uniform(mu_range[0], mu_range[1], size=num_nodes)

    adjacency = torch.tensor(nx.to_numpy_array(graph, dtype=np.float32), dtype=torch.float32)
    edge_attr = _build_edge_attr(graph, rng, mobility_range[0], mobility_range[1])
    node_features = _build_node_features(graph, populations, beta_intra, mu, edge_attr)

    return MetaPopulationGraph(
        adjacency=adjacency,
        edge_attr=edge_attr,
        node_features=node_features,
        populations=torch.tensor(populations, dtype=torch.float32),
        beta_intra=torch.tensor(beta_intra, dtype=torch.float32),
        mu=torch.tensor(mu, dtype=torch.float32),
    )


def generate_homogeneous_metapop_graph(
    num_nodes: int = 12,
    population_size: int = 200,
    beta: float = 0.24,
    mu: float = 0.10,
    mobility: float = 0.12,
    topology: str = "ring",
    seed: int | None = None,
) -> MetaPopulationGraph:
    if topology == "ring":
        graph = nx.cycle_graph(num_nodes)
    elif topology == "complete":
        graph = nx.complete_graph(num_nodes)
    elif topology == "path":
        graph = nx.path_graph(num_nodes)
    else:
        raise ValueError(f"Unsupported topology: {topology}")

    graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    adjacency = torch.tensor(nx.to_numpy_array(graph, dtype=np.float32), dtype=torch.float32)
    edge_attr = torch.zeros((num_nodes, num_nodes, 1), dtype=torch.float32)
    edge_attr[:, :, 0] = adjacency * float(mobility)

    populations = np.full(num_nodes, int(population_size), dtype=np.int64)
    beta_intra = np.full(num_nodes, float(beta), dtype=np.float32)
    mu_arr = np.full(num_nodes, float(mu), dtype=np.float32)
    node_features = _build_node_features(graph, populations, beta_intra, mu_arr, edge_attr)

    return MetaPopulationGraph(
        adjacency=adjacency,
        edge_attr=edge_attr,
        node_features=node_features,
        populations=torch.tensor(populations, dtype=torch.float32),
        beta_intra=torch.tensor(beta_intra, dtype=torch.float32),
        mu=torch.tensor(mu_arr, dtype=torch.float32),
    )


def generate_external_metapop_graph(
    data_dir: str | Path,
    beta_range: tuple[float, float] = (0.10, 0.42),
    mu_range: tuple[float, float] = (0.08, 0.25),
    mobility_scale_range: tuple[float, float] = (0.85, 1.15),
    population_scale_range: tuple[float, float] = (1.0, 1.0),
    population_column: int = 0,
    seed: int | None = None,
) -> MetaPopulationGraph:
    rng = np.random.default_rng(seed)
    template = load_external_network_template(data_dir=data_dir, population_column=population_column)

    graph = nx.from_numpy_array(template.adjacency)
    graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    n = graph.number_of_nodes()

    population_scale = rng.uniform(population_scale_range[0], population_scale_range[1], size=n)
    populations = np.maximum(np.round(template.populations * population_scale), 1.0).astype(np.int64)
    beta_intra = rng.uniform(beta_range[0], beta_range[1], size=n).astype(np.float32)
    mu = rng.uniform(mu_range[0], mu_range[1], size=n).astype(np.float32)
    mobility_scale = float(rng.uniform(mobility_scale_range[0], mobility_scale_range[1]))

    adjacency = torch.tensor(template.adjacency, dtype=torch.float32)
    edge_attr = torch.tensor(template.mobility[:, :, None] * mobility_scale, dtype=torch.float32)
    node_features = _build_node_features(graph, populations, beta_intra, mu, edge_attr)

    return MetaPopulationGraph(
        adjacency=adjacency,
        edge_attr=edge_attr,
        node_features=node_features,
        populations=torch.tensor(populations, dtype=torch.float32),
        beta_intra=torch.tensor(beta_intra, dtype=torch.float32),
        mu=torch.tensor(mu, dtype=torch.float32),
    )


def build_graph(
    graph_kwargs: dict[str, object] | None = None,
    seed: int | None = None,
) -> MetaPopulationGraph:
    params = dict(graph_kwargs or {})
    source = str(params.pop("graph_source", "random"))
    if source == "random":
        return generate_metapop_graph(seed=seed, **params)
    if source == "homogeneous":
        return generate_homogeneous_metapop_graph(seed=seed, **params)
    if source == "external":
        return generate_external_metapop_graph(seed=seed, **params)
    raise ValueError(f"Unsupported graph_source: {source}")


def build_external_graph_kwargs(
    data_dir: str | Path,
    population_column: int = 0,
    beta_min: float = 0.10,
    beta_max: float = 0.42,
    mu_min: float = 0.08,
    mu_max: float = 0.25,
    mobility_scale_min: float = 0.85,
    mobility_scale_max: float = 1.15,
    population_scale_min: float = 0.97,
    population_scale_max: float = 1.03,
) -> dict[str, object]:
    return {
        "graph_source": "external",
        "data_dir": str(data_dir),
        "population_column": int(population_column),
        "beta_range": (float(beta_min), float(beta_max)),
        "mu_range": (float(mu_min), float(mu_max)),
        "mobility_scale_range": (float(mobility_scale_min), float(mobility_scale_max)),
        "population_scale_range": (float(population_scale_min), float(population_scale_max)),
    }
