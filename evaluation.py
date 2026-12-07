"""Metrics, artifacts, and cross-run reporting for graph metamers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from grakel import Graph as GrakelGraph
from grakel import GraphKernel
from torch_geometric.data import Data
from torch_geometric.utils import dense_to_sparse

from experiment import get_target, unpack_output


@dataclass
class MetricTracker:
    minimum_representation_losses: list[float] = field(default_factory=list)
    feature_cosine_all: list[float] = field(default_factory=list)
    feature_cosine_test: list[float] = field(default_factory=list)
    feature_rbf_all: list[float] = field(default_factory=list)
    feature_rbf_test: list[float] = field(default_factory=list)
    adjacency_cosine_all: list[float] = field(default_factory=list)
    adjacency_cosine_test: list[float] = field(default_factory=list)
    wl_structure: list[float] = field(default_factory=list)
    wl_degree: list[float] = field(default_factory=list)
    prediction_match_all: list[float] = field(default_factory=list)
    prediction_match_test: list[float] = field(default_factory=list)
    prediction_js_all: list[float] = field(default_factory=list)
    prediction_js_test: list[float] = field(default_factory=list)
    score_all: list[float] = field(default_factory=list)
    score_test: list[float] = field(default_factory=list)


def prediction_distribution_similarity(original, generated, mask=None):
    original_probability = F.softmax(original, dim=1)
    generated_probability = F.softmax(generated, dim=1)
    epsilon = torch.finfo(original_probability.dtype).eps
    midpoint = 0.5 * (original_probability + generated_probability)

    original_log = torch.log(original_probability.clamp_min(epsilon))
    generated_log = torch.log(generated_probability.clamp_min(epsilon))
    midpoint_log = torch.log(midpoint.clamp_min(epsilon))
    divergence = 0.5 * (
        original_probability * (original_log - midpoint_log)
    ).sum(dim=1) + 0.5 * (
        generated_probability * (generated_log - midpoint_log)
    ).sum(dim=1)
    similarity = (1.0 - divergence / math.log(2.0)).clamp(0.0, 1.0)
    if mask is not None:
        similarity = similarity[mask]
    return similarity.mean().item()


def top1_margin_mean(predictions, mask=None):
    probabilities = F.softmax(predictions, dim=1)
    top_two = probabilities.topk(2, dim=1).values
    margins = top_two[:, 0] - top_two[:, 1]
    if mask is not None:
        margins = margins[mask]
    return margins.mean().item() if margins.numel() else float("nan")


def edge_index_to_upper_vector(edge_index, num_nodes, device):
    source, target = edge_index
    lower = torch.minimum(source, target)
    upper = torch.maximum(source, target)
    pairs = torch.stack([lower[lower < upper], upper[lower < upper]], dim=1)
    pairs = torch.unique(pairs, dim=0)

    vector = torch.zeros(num_nodes * (num_nodes - 1) // 2, device=device)
    if pairs.numel() == 0:
        return vector
    lower, upper = pairs[:, 0].long(), pairs[:, 1].long()
    indices = (
        lower * (num_nodes - 1)
        - lower * (lower - 1) // 2
        + upper
        - lower
        - 1
    )
    vector[indices] = 1.0
    return vector


def masked_upper_vector(edge_index, node_mask, device):
    node_mask = node_mask.bool()
    selected = torch.where(node_mask)[0]
    selected_count = int(selected.numel())
    if selected_count < 2:
        return None

    old_to_new = torch.full(
        (node_mask.numel(),), -1, dtype=torch.long, device=device
    )
    old_to_new[selected] = torch.arange(selected_count, device=device)
    source, target = edge_index
    keep = node_mask[source] & node_mask[target] & (source != target)
    remapped = torch.stack(
        [old_to_new[source[keep]], old_to_new[target[keep]]], dim=0
    )
    return edge_index_to_upper_vector(remapped, selected_count, device)


def to_networkx_graph(edge_index, num_nodes):
    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(edge_index.t().cpu().tolist())
    return graph


def _save_heatmaps(original, generated, artifact_dir: Path, tag: str):
    original_slice = original.detach().cpu().numpy()[:100, :100]
    generated_slice = generated.detach().cpu().numpy()[:100, :100]
    plots = (
        (original_slice, "Original Features", "data_x"),
        (generated_slice, "Generated Features", "x_gen"),
    )
    for values, title, suffix in plots:
        plt.figure(figsize=(8, 6))
        plt.imshow(values, aspect="auto")
        plt.title(f"Heatmap of {title}")
        plt.xlabel("Features")
        plt.ylabel("Nodes")
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(artifact_dir / f"{tag}_{suffix}_heatmap.png")
        plt.close()

    difference = original_slice - generated_slice
    absolute_maximum = np.max(np.abs(difference))
    plt.figure(figsize=(8, 6))
    plt.imshow(
        difference,
        aspect="auto",
        vmin=-absolute_maximum,
        vmax=absolute_maximum,
        cmap="RdBu_r",
    )
    plt.title("Heatmap of Difference (data.x - x_gen)")
    plt.xlabel("Features")
    plt.ylabel("Nodes")
    plt.colorbar(label="Difference Value")
    plt.tight_layout()
    plt.savefig(artifact_dir / f"{tag}_difference_heatmap.png")
    plt.close()


def _append_structure_metrics(tracker, real_graph, generated_graph):
    real = GrakelGraph(
        nx.to_dict_of_lists(real_graph), node_labels={node: "0" for node in real_graph}
    )
    generated = GrakelGraph(
        nx.to_dict_of_lists(generated_graph),
        node_labels={node: "0" for node in generated_graph},
    )
    wl = GraphKernel(
        kernel=[
            {"name": "weisfeiler_lehman", "n_iter": 2},
            {"name": "vertex_histogram"},
        ],
        normalize=True,
    )
    similarity = wl.fit_transform([real, generated])[0, 1]
    tracker.wl_structure.append(similarity)
    print(f"WL (structure-only) sim = {similarity:.4f} (~{similarity * 100:.2f}%)")

    real_degree = GrakelGraph(
        nx.to_dict_of_lists(real_graph),
        node_labels={node: str(real_graph.degree[node]) for node in real_graph},
    )
    generated_degree = GrakelGraph(
        nx.to_dict_of_lists(generated_graph),
        node_labels={node: str(generated_graph.degree[node]) for node in generated_graph},
    )
    wl_degree = GraphKernel(
        kernel=[
            {"name": "weisfeiler_lehman", "n_iter": 2},
            {"name": "vertex_histogram"},
        ],
        normalize=True,
    )
    degree_similarity = wl_degree.fit_transform([real_degree, generated_degree])[0, 1]
    tracker.wl_degree.append(degree_similarity)
    print(
        f"WL (degree-label) sim = {degree_similarity:.4f} "
        f"(~{degree_similarity * 100:.2f}%)"
    )


def evaluate_run(
    args,
    fixed_model,
    data,
    target,
    training_result,
    tracker: MetricTracker,
    artifact_dir: Path,
    tag: str,
):
    device = data.x.device
    adjacency_generator = training_result.adjacency_generator
    feature_generator = training_result.feature_generator
    tracker.minimum_representation_losses.append(
        training_result.minimum_representation_loss
    )

    real_graph = to_networkx_graph(data.edge_index, data.num_nodes)
    adjacency_similarity = None
    adjacency_similarity_test = None
    generated_edge_index = data.edge_index

    if adjacency_generator is not None:
        generated_adjacency = adjacency_generator.inference_adjacency()
        generated_edge_index, _ = dense_to_sparse(generated_adjacency)
        generated_graph = to_networkx_graph(generated_edge_index, data.num_nodes)

        real_upper = edge_index_to_upper_vector(
            data.edge_index, data.num_nodes, device
        )
        generated_upper = edge_index_to_upper_vector(
            generated_edge_index, data.num_nodes, device
        )
        adjacency_similarity = F.cosine_similarity(
            real_upper, generated_upper, dim=0, eps=1e-12
        ).item()
        tracker.adjacency_cosine_all.append(adjacency_similarity)

        real_test = masked_upper_vector(data.edge_index, data.test_mask, device)
        generated_test = masked_upper_vector(
            generated_edge_index, data.test_mask, device
        )
        if real_test is not None and generated_test is not None:
            adjacency_similarity_test = F.cosine_similarity(
                real_test, generated_test, dim=0, eps=1e-12
            ).item()
            tracker.adjacency_cosine_test.append(adjacency_similarity_test)

        possible_edges = data.num_nodes * (data.num_nodes - 1) // 2
        real_count = real_upper.sum().item()
        generated_count = generated_upper.sum().item()
        ratio = generated_count / real_count if real_count else float("nan")
        test_message = (
            "nan"
            if adjacency_similarity_test is None
            else f"{adjacency_similarity_test:.4f}"
        )
        print(
            f"Edge density - Original: {real_count / max(possible_edges, 1):.6f} "
            f"({real_count:.0f}/{possible_edges}); Metamer: "
            f"{generated_count / max(possible_edges, 1):.6f} "
            f"({generated_count:.0f}/{possible_edges}); ratio={ratio:.4f}"
        )
        print(
            f"Structure similarity [cosine] - All nodes: "
            f"adj_upper={adjacency_similarity:.4f}; Test nodes induced: "
            f"adj_upper={test_message}"
        )
        _append_structure_metrics(tracker, real_graph, generated_graph)

    generated_features = data.x
    feature_similarity = None
    feature_similarity_test = None
    if feature_generator is not None:
        generated_features = feature_generator.inference_features()
        evaluation_edge_index = (
            data.edge_index if args.gen_mode == "feat" else generated_edge_index
        )
        generated_target = get_target(
            fixed_model,
            generated_features,
            evaluation_edge_index,
            None,
            args.target_layer,
        )
        representation_loss = torch.norm(generated_target - target) / torch.norm(target)
        print(f"Post-discretization representation loss = {representation_loss.item():.4f}")

        original_flat = data.x.reshape(data.x.size(0), -1)
        generated_flat = generated_features.reshape(generated_features.size(0), -1)
        cosine = F.cosine_similarity(generated_flat, original_flat, dim=1)
        feature_similarity = cosine.mean().item()
        feature_similarity_test = cosine[data.test_mask.bool()].mean().item()

        squared_distance = (generated_flat - original_flat).pow(2).sum(dim=1)
        bandwidth = squared_distance.detach().mean().clamp_min(1e-12)
        rbf = torch.exp(-squared_distance / (2.0 * bandwidth))
        rbf_all = rbf.mean().item()
        rbf_test = rbf[data.test_mask.bool()].mean().item()
        tracker.feature_cosine_all.append(feature_similarity)
        tracker.feature_cosine_test.append(feature_similarity_test)
        tracker.feature_rbf_all.append(rbf_all)
        tracker.feature_rbf_test.append(rbf_test)
        print(
            f"Feature similarity - All nodes: cosine={feature_similarity:.4f}, "
            f"rbf={rbf_all:.4f}; Test nodes: cosine={feature_similarity_test:.4f}, "
            f"rbf={rbf_test:.4f}"
        )

    if args.gen_mode == "adj":
        generated_features, prediction_edges = data.x, generated_edge_index
    elif args.gen_mode == "feat":
        prediction_edges = data.edge_index
    else:
        prediction_edges = generated_edge_index

    torch.save(
        generated_features.detach().cpu(), artifact_dir / f"{tag}_xgen.pt"
    )
    torch.save(data.x.detach().cpu(), artifact_dir / f"{tag}_original_features.pt")
    torch.save(
        generated_features.detach().cpu(), artifact_dir / f"{tag}_metamer_features.pt"
    )

    with torch.no_grad():
        original_prediction, _ = unpack_output(fixed_model(data))
        generated_data = Data(
            x=generated_features, edge_index=prediction_edges
        ).to(device)
        generated_prediction, _ = unpack_output(fixed_model(generated_data))

    js_all = prediction_distribution_similarity(
        original_prediction, generated_prediction
    )
    js_test = prediction_distribution_similarity(
        original_prediction, generated_prediction, data.test_mask
    )
    original_labels = original_prediction.argmax(dim=1)
    generated_labels = generated_prediction.argmax(dim=1)
    flipped = ~original_labels.eq(generated_labels)
    print(
        f"Prediction distribution similarity [0,1] - All: JS_SIM={js_all:.6f}; "
        f"Test: JS_SIM={js_test:.6f}"
    )
    print(
        "Top-1 probability margin - "
        f"All: orig={top1_margin_mean(original_prediction):.6f}, "
        f"metamer={top1_margin_mean(generated_prediction):.6f}; "
        f"Test: orig={top1_margin_mean(original_prediction, data.test_mask):.6f}, "
        f"metamer={top1_margin_mean(generated_prediction, data.test_mask):.6f}; "
        f"Flipped: orig={top1_margin_mean(original_prediction, flipped):.6f}, "
        f"metamer={top1_margin_mean(generated_prediction, flipped):.6f}"
    )

    match_all = original_labels.eq(generated_labels).float().mean().item()
    match_test = original_labels[data.test_mask].eq(
        generated_labels[data.test_mask]
    ).float().mean().item()
    tracker.prediction_match_all.append(match_all)
    tracker.prediction_match_test.append(match_test)
    tracker.prediction_js_all.append(js_all)
    tracker.prediction_js_test.append(js_test)

    if args.gen_mode == "feat":
        score_similarity = feature_similarity
        score_similarity_test = feature_similarity_test
    elif args.gen_mode == "adj":
        score_similarity = adjacency_similarity
        score_similarity_test = (
            adjacency_similarity
            if adjacency_similarity_test is None
            else adjacency_similarity_test
        )
    else:
        score_similarity = 0.5 * (feature_similarity + adjacency_similarity)
        test_adjacency = (
            adjacency_similarity
            if adjacency_similarity_test is None
            else adjacency_similarity_test
        )
        score_similarity_test = 0.5 * (feature_similarity_test + test_adjacency)

    score_all = score_similarity * js_all + (1.0 - score_similarity) * (1.0 - js_all)
    score_test = score_similarity_test * js_test + (
        1.0 - score_similarity_test
    ) * (1.0 - js_test)
    tracker.score_all.append(score_all)
    tracker.score_test.append(score_test)
    print(
        f"Prediction match ratio - All nodes: {match_all:.4f} "
        f"(~{match_all * 100:.2f}%); Test nodes: {match_test:.4f} "
        f"(~{match_test * 100:.2f}%)"
    )
    print(
        f"Score (JS_SIM consistency) - All nodes: {score_all:.4f}; "
        f"Test nodes: {score_test:.4f}"
    )
    _save_heatmaps(data.x, generated_features, artifact_dir, tag)


def _print_summary_line(label, values):
    if values:
        print(f"{label:<39} mean={np.mean(values):.4f}, std={np.std(values):.4f}")


def print_summary(tracker: MetricTracker):
    print("\n===== Summary over runs =====")
    if tracker.minimum_representation_losses:
        values = tracker.minimum_representation_losses
        print(
            "Min representation loss per run:      "
            + ", ".join(f"run{index}={value:.4f}" for index, value in enumerate(values))
        )
        print(f"{'Min representation loss:':<39} mean={np.mean(values):.4f}")

    summaries = (
        ("Feature cosine sim [All nodes]:", tracker.feature_cosine_all),
        ("Feature cosine sim [Test nodes]:", tracker.feature_cosine_test),
        ("Feature RBF sim [All nodes]:", tracker.feature_rbf_all),
        ("Feature RBF sim [Test nodes]:", tracker.feature_rbf_test),
        ("Adj upper-tri cosine [All nodes]:", tracker.adjacency_cosine_all),
        ("Adj upper-tri cosine [Test induced]:", tracker.adjacency_cosine_test),
        ("WL (structure-only) sim:", tracker.wl_structure),
        ("WL (degree-label) sim:", tracker.wl_degree),
        ("Prediction match [All nodes]:", tracker.prediction_match_all),
        ("Prediction match [Test nodes]:", tracker.prediction_match_test),
        ("Prediction JS_SIM [All nodes]:", tracker.prediction_js_all),
        ("Prediction JS_SIM [Test nodes]:", tracker.prediction_js_test),
        ("Score (JS_SIM) [All nodes]:", tracker.score_all),
        ("Score (JS_SIM) [Test nodes]:", tracker.score_test),
    )
    for label, values in summaries:
        _print_summary_line(label, values)
