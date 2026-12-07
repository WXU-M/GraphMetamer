"""Model, dataset, and training helpers for graph-metamer experiments."""

from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid, WikipediaNetwork

from models import ChebNet, GAT, GCN, GIN, GraphGAN, Graphormer, GraphSAGE, M2MGNN


MODEL_NAMES = (
    "GCN",
    "ChebNet",
    "GIN",
    "GAT",
    "GraphSAGE",
    "Graphormer",
    "GraphGAN",
    "M2MGNN",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(name: str, data_root: Path, device: torch.device):
    if name in {"Cora", "CiteSeer", "PubMed"}:
        dataset = Planetoid(root=str(data_root / name), name=name)
    elif name in {"Squirrel", "Chameleon"}:
        dataset = WikipediaNetwork(root=str(data_root / name), name=name)
    else:
        raise ValueError(f"Unknown dataset {name!r}")

    data = dataset[0].to(device)
    if data.train_mask.dim() == 2:
        split_id = 0
        data.train_mask = data.train_mask[:, split_id]
        data.val_mask = data.val_mask[:, split_id]
        data.test_mask = data.test_mask[:, split_id]
    return dataset, data


def build_model(
    model_type: str,
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    m2m_num_chunks: int | None = None,
):
    constructors = {
        "GCN": GCN,
        "ChebNet": ChebNet,
        "GIN": GIN,
        "GAT": GAT,
        "GraphSAGE": GraphSAGE,
        "Graphormer": Graphormer,
        "GraphGAN": GraphGAN,
    }
    if model_type == "M2MGNN":
        chunks = m2m_num_chunks if m2m_num_chunks is not None else out_channels
        return M2MGNN(in_channels, hidden_channels, out_channels, num_chunks=chunks)
    try:
        return constructors[model_type](in_channels, hidden_channels, out_channels)
    except KeyError as exc:
        raise ValueError(f"Unknown model_type {model_type!r}") from exc


def unpack_output(output):
    """Return ``(prediction, regularizer)`` for both supported output styles."""
    if isinstance(output, (tuple, list)) and len(output) == 2:
        return output[0], output[1]
    return output, None


def classification_loss(output: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor):
    selected = output[mask]
    with torch.no_grad():
        logsumexp = torch.logsumexp(selected, dim=1)
        is_log_probability = (
            torch.isfinite(logsumexp).all().item()
            and torch.allclose(
                logsumexp,
                torch.zeros_like(logsumexp),
                atol=1e-3,
                rtol=1e-3,
            )
            and selected.max().item() <= 1e-3
        )
    if is_log_probability:
        return F.nll_loss(selected, labels[mask])
    return F.cross_entropy(selected, labels[mask])


@torch.no_grad()
def evaluate_base_model(model, data, model_type: str, m2m_lambda: float):
    model.eval()
    prediction, regularizer = unpack_output(model(data))
    losses = []
    accuracies = []
    for mask in (data.train_mask, data.val_mask, data.test_mask):
        loss = classification_loss(prediction, data.y, mask)
        if model_type == "M2MGNN" and regularizer is not None:
            loss = loss + m2m_lambda * regularizer
        losses.append(float(loss.item()))

        labels = prediction[mask].argmax(dim=1)
        accuracies.append(labels.eq(data.y[mask]).float().mean().item())
    return losses, accuracies


def train_base_model(model, data, args, checkpoint_path: Path) -> float:
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr_model, weight_decay=args.wd_model
    )
    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    print(f"Training {args.model_type}...")
    for epoch in range(1, args.num_epochs_model + 1):
        model.train()
        optimizer.zero_grad()
        prediction, regularizer = unpack_output(model(data))
        train_loss = classification_loss(prediction, data.y, data.train_mask)
        if args.model_type == "M2MGNN" and regularizer is not None:
            train_loss = train_loss + args.m2m_lam * regularizer
        train_loss.backward()
        optimizer.step()

        losses, accuracies = evaluate_base_model(
            model, data, args.model_type, args.m2m_lam
        )
        _, val_loss, _ = losses
        train_acc, val_acc, test_acc = accuracies

        if epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d}, TrainLoss={train_loss.item():.4f}, "
                f"ValLoss={val_loss:.4f}, TrainAcc={train_acc:.4f}, "
                f"ValAcc={val_acc:.4f}, TestAcc={test_acc:.4f}"
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= args.patience2:
            print(
                f"Early stopping at epoch {epoch}. "
                f"Best validation loss: {best_val_loss:.4f}"
            )
            break

    if best_state is None:
        raise RuntimeError("Base-model training did not produce a checkpoint")
    torch.save(best_state, checkpoint_path)
    print(f"Saved best model to {checkpoint_path}")
    return best_val_loss


def get_target(model, x, edge_index, edge_weight, layer: int):
    """Extract the representation optimized by the metamer generator."""
    data = Data(x=x, edge_index=edge_index).to(x.device)

    if isinstance(model, GraphGAN):
        if layer == 1:
            return model(data, edge_weight=edge_weight, return_embeddings=True)
        return model(data, edge_weight=edge_weight)

    if isinstance(model, (Graphormer, M2MGNN)):
        if layer == 1:
            return model(data, edge_weight=edge_weight, return_first_layer=True)
        prediction, _ = unpack_output(model(data, edge_weight=edge_weight))
        if isinstance(model, M2MGNN):
            return F.log_softmax(prediction, dim=1)
        return prediction

    if layer == 1:
        hidden = (
            model.conv1(x, edge_index, edge_weight=edge_weight)
            if isinstance(model, (GCN, ChebNet))
            else model.conv1(x, edge_index)
        )
        return F.relu(hidden)

    hidden = (
        model.conv1(x, edge_index, edge_weight=edge_weight)
        if isinstance(model, (GCN, ChebNet))
        else model.conv1(x, edge_index)
    )
    hidden = F.dropout(F.relu(hidden), training=False)
    output = (
        model.conv2(hidden, edge_index, edge_weight=edge_weight)
        if isinstance(model, (GCN, ChebNet))
        else model.conv2(hidden, edge_index)
    )
    return F.log_softmax(output, dim=1)
