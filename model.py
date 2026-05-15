from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from data import MetaPopulationGraph


class NodeFeatureEncoder(nn.Module):
    def __init__(self, node_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        return self.net(node_features)


class EdgeFeatureEncoder(nn.Module):
    def __init__(self, edge_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        if edge_attr.dim() == 2:
            edge_attr = edge_attr.unsqueeze(-1)
        return self.net(edge_attr)


class IntraPopulationSIRModule(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.threshold_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )

    def forward(
        self,
        node_embedding: torch.Tensor,
        populations: torch.Tensor,
        beta_intra: torch.Tensor,
        mu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sir_stats = torch.stack(
            [
                populations / torch.clamp(populations.max(), min=1.0),
                beta_intra,
                beta_intra / torch.clamp(mu, min=1e-3),
            ],
            dim=-1,
        )
        hidden = self.net(torch.cat([node_embedding, sir_stats], dim=-1))
        candidate_threshold = self.threshold_head(hidden).squeeze(-1)
        return hidden, candidate_threshold


class EdgePropagationLearner(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        pair_dim = hidden_dim * 3
        self.prob_head = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.weight_head = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_hidden: torch.Tensor,
        edge_hidden: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = node_hidden.size(0)
        src = node_hidden.unsqueeze(1).expand(n, n, -1)
        dst = node_hidden.unsqueeze(0).expand(n, n, -1)
        pair_feature = torch.cat([src, dst, edge_hidden], dim=-1)
        edge_prob = torch.sigmoid(self.prob_head(pair_feature)).squeeze(-1) * adjacency
        edge_weight = F.softplus(self.weight_head(pair_feature)).squeeze(-1) * adjacency
        return edge_prob, edge_weight


class InterPopulationGNNModule(nn.Module):
    def __init__(self, hidden_dim: int, num_layers: int) -> None:
        super().__init__()
        self.edge_learner = EdgePropagationLearner(hidden_dim)
        self.updates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])

    def forward(
        self,
        node_hidden: torch.Tensor,
        edge_hidden: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = node_hidden
        last_prob = torch.zeros_like(adjacency)
        last_weight = torch.zeros_like(adjacency)

        for update, norm in zip(self.updates, self.norms):
            last_prob, last_weight = self.edge_learner(h, edge_hidden, adjacency)
            aggregated = (last_prob * last_weight) @ h
            updated = update(torch.cat([h, aggregated], dim=-1))
            h = norm(h + updated)
        return h, last_prob, last_weight


class FineThresholdModule(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.node_threshold_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )
        self.cp_c_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )

    def forward(
        self,
        sir_hidden: torch.Tensor,
        gnn_hidden: torch.Tensor,
        candidate_threshold: torch.Tensor,
        alpha: torch.Tensor,
        temperature: float,
    ) -> dict[str, torch.Tensor]:
        alpha_column = torch.full_like(candidate_threshold.unsqueeze(-1), float(alpha.item()))
        fused = self.fuse(torch.cat([sir_hidden, gnn_hidden, candidate_threshold.unsqueeze(-1)], dim=-1))
        node_thresholds = self.node_threshold_head(fused).squeeze(-1)
        critical_ratio = self.cp_c_head(fused).squeeze(-1)
        node_spread_probability = torch.sigmoid((alpha_column.squeeze(-1) - node_thresholds) / max(float(temperature), 1e-6))
        global_threshold = node_thresholds.mean()
        global_outbreak_probability = node_spread_probability.mean()
        return {
            "node_thresholds": node_thresholds,
            "global_threshold": global_threshold,
            "node_spread_probability": node_spread_probability,
            "global_outbreak_probability": global_outbreak_probability,
            "critical_ratio_cp_over_c": critical_ratio,
        }


class MetaThresholdGNN(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.node_encoder = NodeFeatureEncoder(node_dim, hidden_dim)
        self.edge_encoder = EdgeFeatureEncoder(edge_dim, hidden_dim)
        self.intra_sir = IntraPopulationSIRModule(hidden_dim)
        self.inter_gnn = InterPopulationGNNModule(hidden_dim, num_layers)
        self.fine_threshold = FineThresholdModule(hidden_dim)

    def forward(
        self,
        graph: MetaPopulationGraph,
        alpha: float | torch.Tensor = 1.0,
        temperature: float = 0.10,
    ) -> dict[str, torch.Tensor]:
        alpha_tensor = torch.as_tensor(alpha, dtype=graph.node_features.dtype, device=graph.node_features.device)

        node_embedding = self.node_encoder(graph.node_features)
        edge_embedding = self.edge_encoder(graph.edge_attr)
        sir_hidden, candidate_threshold = self.intra_sir(
            node_embedding=node_embedding,
            populations=graph.populations,
            beta_intra=graph.beta_intra,
            mu=graph.mu,
        )
        gnn_hidden, edge_prob, edge_weight = self.inter_gnn(
            node_hidden=node_embedding,
            edge_hidden=edge_embedding,
            adjacency=graph.adjacency,
        )
        threshold_outputs = self.fine_threshold(
            sir_hidden=sir_hidden,
            gnn_hidden=gnn_hidden,
            candidate_threshold=candidate_threshold,
            alpha=alpha_tensor,
            temperature=temperature,
        )

        return {
            "node_feature_embedding": node_embedding,
            "edge_feature_embedding": edge_embedding,
            "sir_hidden": sir_hidden,
            "candidate_node_thresholds_v": candidate_threshold,
            "edge_true_propagation_prob_uv": edge_prob,
            "edge_weight_uv": edge_weight,
            "critical_ratio_cp_over_c": threshold_outputs["critical_ratio_cp_over_c"],
            "node_thresholds": threshold_outputs["node_thresholds"],
            "global_threshold": threshold_outputs["global_threshold"],
            "global_outbreak_probability_R": threshold_outputs["global_outbreak_probability"],
            "node_spread_probability": threshold_outputs["node_spread_probability"],
            "node_adoption": threshold_outputs["node_spread_probability"],
            "global_spread_probability": threshold_outputs["global_outbreak_probability"],
            "activated_community_ratio": (threshold_outputs["node_spread_probability"] >= 0.5).to(node_embedding.dtype).mean(),
            "alpha": alpha_tensor,
        }
