from __future__ import annotations

import torch

from data import MetaPopulationGraph
from model import MetaThresholdGNN


def global_threshold_from_nodes(node_thresholds: torch.Tensor) -> torch.Tensor:
    return node_thresholds.mean()


def adoption_from_thresholds(
    node_thresholds: torch.Tensor,
    alpha: float | torch.Tensor,
    temperature: float = 0.10,
) -> torch.Tensor:
    alpha_tensor = torch.as_tensor(alpha, dtype=node_thresholds.dtype, device=node_thresholds.device)
    temperature = max(float(temperature), 1e-6)
    return torch.sigmoid((alpha_tensor - node_thresholds) / temperature)


def infer_thresholds(
    model: MetaThresholdGNN,
    graph: MetaPopulationGraph,
    alpha: float = 1.0,
    temperature: float = 0.10,
) -> dict[str, torch.Tensor]:
    model.eval()
    with torch.no_grad():
        outputs = model(graph, alpha=alpha, temperature=temperature)
    outputs["global_threshold"] = global_threshold_from_nodes(outputs["node_thresholds"])
    return outputs
