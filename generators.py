"""Differentiable graph and feature generators used to create metamers."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import dense_to_sparse

from experiment import get_target


def feature_density(features: torch.Tensor) -> float:
    return (features != 0).float().mean().item()


def adjacency_density(edge_index: torch.LongTensor, num_nodes: int) -> float:
    edges = torch.stack([edge_index[0], edge_index[1]], dim=1)
    edges = torch.sort(edges, dim=1).values
    unique_edges = torch.unique(edges[edges[:, 0] < edges[:, 1]], dim=0)
    possible_edges = num_nodes * (num_nodes - 1) / 2
    return float(unique_edges.size(0) / possible_edges)


class BinarizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, threshold):
        return (values >= threshold).float()

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


class TriangularSTEAdjacency(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        initial_density: float,
        scale: float = 10.0,
        margin_weight: float = 1e-3,
        density_weight: float = 1.0,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        triangle = torch.triu_indices(num_nodes, num_nodes, offset=1)
        self.register_buffer("triangle_rows", triangle[0])
        self.register_buffer("triangle_cols", triangle[1])
        self.num_possible_edges = triangle.size(1)

        initialization_scale = math.sqrt(2.0 / self.num_possible_edges)
        self.logits = nn.Parameter(
            torch.randn(self.num_possible_edges) * initialization_scale
        )
        density = max(1e-6, min(initial_density, 1.0 - 1e-6))
        density_logit = math.log(density / (1.0 - density))
        self.log_density = nn.Parameter(torch.tensor(density_logit, dtype=torch.float32))

        self.scale = scale
        self.margin_weight = margin_weight
        self.density_weight = density_weight
        self.last_margin = None
        self.last_density_regularizer = None

    def _probabilities_and_density(self):
        probabilities = torch.sigmoid(self.scale * self.logits)
        density = torch.sigmoid(self.log_density)
        return probabilities, density

    def _matrix_from_upper_triangle(self, values):
        adjacency = torch.zeros(
            self.num_nodes, self.num_nodes, device=values.device, dtype=values.dtype
        )
        adjacency[self.triangle_rows, self.triangle_cols] = values
        adjacency[self.triangle_cols, self.triangle_rows] = values
        return adjacency

    def forward(self):
        probabilities, density = self._probabilities_and_density()
        self.last_density_regularizer = (
            probabilities.mean() - density
        ).pow(2) * self.density_weight

        count = max(1, int(density.detach().item() * self.num_possible_edges))
        threshold = torch.topk(probabilities, count).values.min().detach()
        hard = BinarizeSTE.apply(probabilities, threshold)
        straight_through = probabilities + (hard - probabilities).detach()
        self.last_margin = (
            probabilities * (1.0 - probabilities)
        ).mean() * self.margin_weight
        return self._matrix_from_upper_triangle(straight_through)

    def regularization_loss(self):
        loss = self.logits.new_tensor(0.0)
        if self.last_margin is not None:
            loss = loss + self.last_margin
        if self.last_density_regularizer is not None:
            loss = loss + self.last_density_regularizer
        return loss

    @torch.no_grad()
    def inference_adjacency(self):
        probabilities, density = self._probabilities_and_density()
        count = max(1, int(density.item() * self.num_possible_edges))
        threshold = torch.topk(probabilities, count).values.min()
        return self._matrix_from_upper_triangle((probabilities >= threshold).float())


class DiscreteFeatureGenerator(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        num_features: int,
        mean: torch.Tensor,
        std: torch.Tensor,
        initial_density: float,
        scale: float = 10.0,
        margin_weight: float = 1e-3,
        density_weight: float = 1.0,
    ):
        super().__init__()
        self.logits = nn.Parameter(
            mean.repeat(num_nodes, 1)
            + std.repeat(num_nodes, 1)
            * torch.randn(num_nodes, num_features, device=mean.device)
        )
        density = torch.clamp(
            torch.tensor(initial_density, device=mean.device), 1e-6, 1.0 - 1e-6
        )
        self.log_density = nn.Parameter(torch.log(density / (1.0 - density)))
        self.scale = scale
        self.margin_weight = margin_weight
        self.density_weight = density_weight
        self.last_margin = None
        self.last_density_regularizer = None

    def _discretize(self, probabilities):
        flat = probabilities.reshape(-1)
        density = torch.sigmoid(self.log_density)
        count = max(1, int(density.detach().item() * flat.numel()))
        threshold = torch.topk(flat, count).values.min().detach()
        return (probabilities >= threshold).float()

    def forward(self):
        probabilities = torch.sigmoid(self.scale * self.logits)
        density = torch.sigmoid(self.log_density)
        self.last_density_regularizer = (
            probabilities.mean() - density
        ).pow(2) * self.density_weight
        hard = self._discretize(probabilities)
        self.last_margin = (
            probabilities * (1.0 - probabilities)
        ).mean() * self.margin_weight
        return probabilities + (hard - probabilities).detach()

    def regularization_loss(self):
        loss = self.logits.new_tensor(0.0)
        if self.last_margin is not None:
            loss = loss + self.last_margin
        if self.last_density_regularizer is not None:
            loss = loss + self.last_density_regularizer
        return loss

    @torch.no_grad()
    def inference_features(self):
        return self._discretize(torch.sigmoid(self.scale * self.logits))


class ContinuousFeatureGenerator(nn.Module):
    def __init__(self, original_features, mean, std):
        super().__init__()
        initialization = mean + std * torch.randn_like(original_features)
        self.parameters_tensor = nn.Parameter(initialization)

    def forward(self):
        return F.relu(self.parameters_tensor)

    def regularization_loss(self):
        return self.parameters_tensor.new_tensor(0.0)

    @torch.no_grad()
    def inference_features(self):
        return self.forward().detach()


@dataclass
class GeneratorTrainingResult:
    adjacency_generator: TriangularSTEAdjacency | None
    feature_generator: DiscreteFeatureGenerator | ContinuousFeatureGenerator | None
    best_loss: float
    minimum_representation_loss: float


def build_generators(args, data, num_features, mean, std):
    adjacency_generator = None
    feature_generator = None

    if args.gen_mode in {"adj", "both"}:
        adjacency_generator = TriangularSTEAdjacency(
            data.num_nodes,
            adjacency_density(data.edge_index, data.num_nodes),
        ).to(data.x.device)

    if args.gen_mode in {"feat", "both"}:
        if args.feat_gen_type == "dis":
            feature_generator = DiscreteFeatureGenerator(
                data.num_nodes,
                num_features,
                mean,
                std,
                feature_density(data.x),
            ).to(data.x.device)
        else:
            feature_generator = ContinuousFeatureGenerator(data.x, mean, std).to(
                data.x.device
            )
    return adjacency_generator, feature_generator


def train_generators(args, fixed_model, data, target, num_features, mean, std):
    adjacency_generator, feature_generator = build_generators(
        args, data, num_features, mean, std
    )
    parameters = []
    if adjacency_generator is not None:
        parameters.extend(adjacency_generator.parameters())
    if feature_generator is not None:
        parameters.extend(feature_generator.parameters())
    optimizer = torch.optim.Adam(parameters, lr=args.lr_gen)

    best_loss = float("inf")
    minimum_representation_loss = float("inf")
    best_adjacency_state = None
    best_feature_state = None
    no_improvement = 0

    print("Training generator...")
    for epoch in range(1, args.num_epochs_gen + 1):
        optimizer.zero_grad()
        if adjacency_generator is None:
            edge_index, edge_weight = data.edge_index, None
        else:
            adjacency = adjacency_generator()
            edge_index, edge_weight = dense_to_sparse(adjacency)

        generated_features = (
            data.x if feature_generator is None else feature_generator()
        )
        generated_target = get_target(
            fixed_model,
            generated_features,
            edge_index,
            edge_weight,
            args.target_layer,
        )
        representation_loss = torch.norm(generated_target - target) / torch.norm(target)
        minimum_representation_loss = min(
            minimum_representation_loss, representation_loss.item()
        )

        adjacency_regularizer = representation_loss.new_tensor(0.0)
        feature_regularizer = representation_loss.new_tensor(0.0)
        if adjacency_generator is not None:
            adjacency_regularizer = adjacency_generator.regularization_loss()
        if feature_generator is not None:
            feature_regularizer = feature_generator.regularization_loss()
        total_loss = (
            representation_loss + adjacency_regularizer + feature_regularizer
        )
        total_loss.backward()
        optimizer.step()

        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_adjacency_state = (
                copy.deepcopy(adjacency_generator.state_dict())
                if adjacency_generator is not None
                else None
            )
            best_feature_state = (
                copy.deepcopy(feature_generator.state_dict())
                if feature_generator is not None
                else None
            )
            no_improvement = 0
        else:
            no_improvement += 1

        if epoch % 10 == 0:
            print(
                f"Gen Epoch {epoch:03d}, Loss_base={representation_loss.item():.4f}, "
                f"Reg_adj={adjacency_regularizer.item():.4f}, "
                f"Reg_feat={feature_regularizer.item():.4f}, "
                f"Loss_total={total_loss.item():.4f} "
                f"(best={best_loss:.4f}, no_improve={no_improvement})"
            )
        if no_improvement >= args.patience1:
            print(
                f"Early stopping at epoch {epoch} "
                f"(no improvement in last {args.patience1} epochs)."
            )
            break

    if best_adjacency_state is not None:
        adjacency_generator.load_state_dict(best_adjacency_state)
    if best_feature_state is not None:
        feature_generator.load_state_dict(best_feature_state)
    print(f"Training finished. Best loss={best_loss:.4f}.")
    return GeneratorTrainingResult(
        adjacency_generator,
        feature_generator,
        best_loss,
        minimum_representation_loss,
    )
