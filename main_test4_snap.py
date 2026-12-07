import random
import hashlib

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.utils import dense_to_sparse
import networkx as nx
from grakel import Graph as GrakelGraph, GraphKernel
from torch_geometric.data import Data

import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from pathlib import Path


import copy

from models import GCN,GIN,GAT,ChebNet,GraphSAGE,Graphormer,M2MGNN




import argparse

# Default project and data directory constants


# ------------------ Hyperparameters ------------------
def get_command_line_parser():
    parser = argparse.ArgumentParser(
        description="Graph model with SNAP auxiliary alignment and sensitivity regularization"
    )

    parser.add_argument('--dataset_name', type=str, default='CiteSeer',
                        choices=['Cora', 'CiteSeer', 'PubMed', 'Squirrel', 'Chameleon'],
                        help='Specific dataset name or variant')
    # Model hyperparameters
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--model_type', type=str, default='ChebNet',
                        choices=['GCN', 'ChebNet', 'GIN', 'GAT', 'GraphSAGE', 'Graphormer', 'GraphGAN','M2MGNN'],
                        help='Type of graph model to use')
    parser.add_argument('--target_layer', type=int, default=1,
                        choices=[1, 2],
                        help='Which layer to target (1 or 2)')
    parser.add_argument('--gen_mode', type=str, default='feat',
                        choices=['adj', 'feat', 'both'],
                        help='Generation mode: adjacency matrix, features, or both')
    parser.add_argument('--feat_gen_type', type=str, default='dis',
                        choices=['con', 'dis'],
                        help='Feature generator type: con for continuous, dis for discrete')
    parser.add_argument('--hidden_channels', type=int, default=32,
                        help='Number of hidden channels in the model')

    # Optimization parameters
    parser.add_argument('--lr_model', type=float, default=0.001,
                        help='Learning rate for the model')
    parser.add_argument('--wd_model', type=float, default=5e-4,
                        help='Weight decay for the model optimizer')
    parser.add_argument('--lr_gen', type=float, default=5e-4,
                        help='Learning rate for the generator')

    # Training schedule
    parser.add_argument('--num_epochs_model', type=int, default=10000,
                        help='Number of epochs to train the model')
    parser.add_argument('--num_epochs_gen', type=int, default=10000,
                        help='Number of epochs to train the generator')
    parser.add_argument('--patience1', type=int, default=5000,
                        help='Early stopping patience for the model')
    parser.add_argument('--patience2', type=int, default=100,
                        help='Early stopping patience for the generator')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Threshold value for classification')
    parser.add_argument('--m2m_num_chunks', type=int, default=2,
                        help='M2MGNN: number of chunks C (default: num_classes)')
    parser.add_argument('--m2m_lam', type=float, default=1,
                        help='M2MGNN: lambda for Lreg (default: 0.1)')
    parser.add_argument('--snap_kernel', type=str, default='laplacian',
                        choices=['laplacian', 'gaussian'],
                        help='Centered half-kernel used to convert SNAP disagreement into weights')
    parser.add_argument('--snap_scale', type=str, default='median',
                        choices=['median', 'mad'],
                        help='Robust scale estimator used by SNAP')
    parser.add_argument('--use_snap_aux', action='store_true',
                        help='Train the ordinary GNN with a SNAP landmark-kernel auxiliary task')
    parser.add_argument('--snap_aux_lam', type=float, default=0.05,
                        help='Weight of the SNAP auxiliary loss during base-model training')
    parser.add_argument('--snap_aux_warmup', type=int, default=200,
                        help='Epochs used to linearly warm up the SNAP auxiliary loss')
    parser.add_argument('--snap_kernel_interval', type=int, default=1,
                        help='Compute graph-kernel auxiliary and sensitivity losses every N model epochs')
    parser.add_argument('--snap_aux_num_anchors', type=int, default=32,
                        help='Number of feature-dependent SNAP landmarks used by the auxiliary task')
    parser.add_argument('--snap_aux_pcgrad', action='store_true',
                        help='Project conflicting SNAP auxiliary gradients away from the main-loss gradient')
    parser.add_argument('--use_snap_sensitivity', action='store_true',
                        help='Require kernel-different feature views to have sufficiently different hidden states')
    parser.add_argument('--snap_sensitivity_lam', type=float, default=0.1,
                        help='Weight of the SNAP kernel-aware sensitivity loss')
    parser.add_argument('--snap_sensitivity_margin', type=float, default=1.0,
                        help='Required hidden-distance multiplier relative to self-kernel distance')
    parser.add_argument('--snap_sensitivity_rate', type=float, default=0.02,
                        help='Per-entry feature perturbation probability for sensitivity views')
    parser.add_argument('--snap_sensitivity_nodes', type=int, default=256,
                        help='Deprecated compatibility option; sensitivity is measured only on SNAP landmarks')

    return parser

if __name__ == '__main__':
    parser = get_command_line_parser()
    args = parser.parse_args()
    # ------------------ Fix random seed ------------------
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ------------------ Load data ------------------
    DATASET_NAME = args.dataset_name
    if DATASET_NAME in ['Cora', 'CiteSeer', 'PubMed']:
        dataset = Planetoid(root=f'data/{DATASET_NAME}', name=DATASET_NAME)
    elif DATASET_NAME in ['Squirrel', 'Chameleon']:
        dataset = WikipediaNetwork(root=f'data/{DATASET_NAME}', name=DATASET_NAME)
    else:
        raise ValueError(f"Unknown dataset {DATASET_NAME!r}")
    data = dataset[0].to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    device = data.x.device
    mean = data.x.mean(dim=0, keepdim=True)
    std  = data.x.std(dim=0, keepdim=True)
    density = (data.x != 0).float().mean().item()  # 或者 x.float().mean().item() 仅当确认为0/1
    print("density =", density)
    print("min/max:", float(data.x.min()), float(data.x.max()))
    split_id = 0
    if data.train_mask.dim() == 2:
        data.train_mask = data.train_mask[:, split_id]
        data.val_mask   = data.val_mask[:,   split_id]
        data.test_mask  = data.test_mask[:,  split_id]



    @torch.no_grad()
    def build_normalized_adjacency(edge_index, num_nodes: int,
                                   dtype=torch.float32):
        """Build P = D^{-1/2} A D^{-1/2} without self-loops."""
        src, dst = edge_index
        non_loop = src.ne(dst)
        src, dst = src[non_loop], dst[non_loop]

        degree = torch.zeros(num_nodes, device=edge_index.device, dtype=dtype)
        degree.index_add_(
            0, dst, torch.ones(dst.numel(), device=edge_index.device, dtype=dtype)
        )
        degree_inv_sqrt = degree.clamp_min(1.0).pow(-0.5)
        values = degree_inv_sqrt[dst] * degree_inv_sqrt[src]
        return torch.sparse_coo_tensor(
            torch.stack([dst, src], dim=0),
            values,
            (num_nodes, num_nodes),
            device=edge_index.device,
        ).coalesce()


    def rooted_neighborhood_views(node_features, normalized_adjacency):
        """Return normalized root and one-step neighbor feature maps."""
        root = node_features.float()
        neighbor = torch.sparse.mm(normalized_adjacency, root)
        return tuple(
            F.normalize(view, p=2, dim=1, eps=1e-12)
            for view in (root, neighbor)
        )


    def rooted_neighborhood_kernel(node_features, normalized_adjacency,
                                   anchor_idx):
        """Equal-weight cosine kernel over the X and PX views."""
        views = rooted_neighborhood_views(node_features, normalized_adjacency)
        kernel = sum(
            view @ view.index_select(0, anchor_idx).t()
            for view in views
        ) / len(views)
        return kernel




    @torch.no_grad()
    def compute_snap_weights(x, kernel: str = 'laplacian', scale_estimator: str = 'median') -> torch.Tensor:
        """Compute centered SNAP weights from node features without an NxN distance matrix."""
        x = x.detach().float()
        num_nodes = x.size(0)
        if num_nodes == 0:
            return x.new_empty(0)
        if num_nodes == 1:
            return x.new_ones(1)

        # D_i = sum_j ||x_i - x_j||_2^2, evaluated exactly in O(NF).
        sq_norm = x.square().sum(dim=1)
        feature_sum = x.sum(dim=0)
        total_sq_norm = sq_norm.sum()
        disagreement = (
            num_nodes * sq_norm + total_sq_norm - 2.0 * (x @ feature_sum)
        ).clamp_min(0.0)

        eps = torch.finfo(x.dtype).eps
        relative = disagreement / disagreement.sum().clamp_min(eps)
        shifted = relative - relative.min()
        shifted_median = shifted.median()

        if scale_estimator == 'mad':
            base_scale = (shifted - shifted_median).abs().median()
            factor = 1.4427 if kernel == 'laplacian' else 2.2631
        else:
            base_scale = shifted_median
            factor = 1.4427 if kernel == 'laplacian' else 1.4826

        scale = factor * base_scale
        if scale <= eps:
            positive = shifted[shifted > eps]
            scale = positive.median() if positive.numel() > 0 else shifted.new_tensor(1.0)
        scale = scale.clamp_min(eps)

        if kernel == 'gaussian':
            scores = torch.exp(-shifted.square() / (2.0 * scale.square()))
        else:
            scores = torch.exp(-shifted / scale)
        scores = scores.clamp_min(eps)
        return scores / scores.sum().clamp_min(eps)


    @torch.no_grad()
    def select_snap_anchor_indices(x, num_anchors: int, kernel: str,
                                   scale_estimator: str) -> torch.Tensor:
        weights = compute_snap_weights(x, kernel=kernel, scale_estimator=scale_estimator)
        num_anchors = max(1, min(int(num_anchors), x.size(0)))

        # Canonical order: high agreement to low agreement. Split the complete
        # SNAP rank into equal-width strata and take the midpoint of each one.
        # Unlike cumulative-mass sampling, every agreement level receives the
        # same landmark budget regardless of its total SNAP probability mass.
        sorted_idx = torch.argsort(weights, descending=True)
        positions = torch.floor(
            (
                torch.arange(num_anchors, device=x.device, dtype=weights.dtype)
                + 0.5
            )
            * x.size(0)
            / num_anchors
        ).long().clamp_max(x.size(0) - 1)

        return sorted_idx.index_select(0, positions).contiguous()


    @torch.no_grad()
    def build_rooted_kernel_reference(x, edge_index, num_nodes: int,
                                      num_anchors: int, snap_kernel: str,
                                      scale_estimator: str):
        """Select fixed landmarks and build the N x R root-neighbor target."""
        normalized_adjacency = build_normalized_adjacency(
            edge_index, num_nodes, dtype=torch.float32
        )
        views = rooted_neighborhood_views(x, normalized_adjacency)
        landmark_features = torch.cat(views, dim=1)
        anchor_idx = select_snap_anchor_indices(
            landmark_features,
            num_anchors=num_anchors,
            kernel=snap_kernel,
            scale_estimator=scale_estimator,
        )
        target = sum(
            view @ view.index_select(0, anchor_idx).t()
            for view in views
        ) / len(views)
        return anchor_idx, normalized_adjacency, target



    if args.use_snap_aux:
        if args.snap_kernel_interval <= 0:
            raise ValueError("--snap_kernel_interval must be positive")
        print(
            f"Enabled SNAP auxiliary task: lambda={args.snap_aux_lam}, "
            f"warmup={args.snap_aux_warmup}, anchors={args.snap_aux_num_anchors}, "
            f"interval={args.snap_kernel_interval}, "
            f"kernel=RootedNeighborhoodCosine[X,PX,(I-P)X], "
            f"landmarks=uniform-SNAP-rank, "
            f"snap={args.snap_kernel}-{args.snap_scale}, "
            f"pcgrad={args.snap_aux_pcgrad}. "
            f"The GNN forward path is unchanged."
        )
    if args.use_snap_sensitivity:
        if not args.use_snap_aux:
            raise ValueError("--use_snap_sensitivity requires --use_snap_aux")
        if not 0.0 < args.snap_sensitivity_rate < 1.0:
            raise ValueError("--snap_sensitivity_rate must be in (0, 1)")
        print(
            f"Enabled SNAP kernel-aware sensitivity: "
            f"lambda={args.snap_sensitivity_lam}, "
            f"margin={args.snap_sensitivity_margin}, "
            f"rate={args.snap_sensitivity_rate}, "
            f"kernel=all nodes to fixed SNAP landmarks with three graph views."
        )

    # def compute_dist_matrix(data, max_dist=10):
    #
    #     G = to_networkx(data, to_undirected=True)
    #
    #     lengths = dict(nx.all_pairs_shortest_path_length(G, cutoff=max_dist))
    #     N = data.num_nodes
    #
    #     dist = torch.full((N, N), max_dist, dtype=torch.long)
    #     for i, nbrs in lengths.items():
    #         for j, d in nbrs.items():
    #             dist[i, j] = d
    #     return dist

    #  data
    # data.dist = compute_dist_matrix(data, max_dist=10)

    cosine_sims = []  # 存 feature cosine sim（仅 feat/both 时有）
    adj_sims = []  # 存 adj upper-tri cosine sim（仅 adj/both 时有）
    wl_sims = []
    wl_degree_sims = []
    cosine_sims_test = []
    rbf_sims_all = []
    rbf_sims_test = []
    adj_sims_test = []
    match_ratios = []
    match_ratios_test = []
    js_sims = []
    js_sims_test = []
    Sorce = []
    Sorce_test = []

    for run in range(5):
        ckpt_dir = Path("checkpoints") / args.dataset_name / args.model_type
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        tag_parts = [
            f"ds={args.dataset_name}",
            f"model={args.model_type}",
            f"h={args.hidden_channels}",
            f"featgen={args.feat_gen_type}",
        ]
        if args.use_snap_aux:
            tag_parts.extend([
                "saux=1",
                f"slam={args.snap_aux_lam:g}",
                f"ski={args.snap_kernel_interval}",
                f"sa={args.snap_aux_num_anchors}",
                "gk=root-neighbor-cosine",
                "snapselect=uniform-rank",
                f"snap={args.snap_kernel}-{args.snap_scale}",
                f"spc={int(args.snap_aux_pcgrad)}",
            ])
        if args.use_snap_sensitivity:
            tag_parts.extend([
                "ssens=1",
                f"ssl={args.snap_sensitivity_lam:g}",
                f"ssm={args.snap_sensitivity_margin:g}",
                f"ssr={args.snap_sensitivity_rate:g}",
            ])
        tag_parts.append(f"run={run}")
        tag = "_".join(tag_parts)

        # Linux commonly limits each filename component to 255 bytes.
        if len(tag.encode("utf-8")) > 180:
            config_digest = hashlib.sha1(tag.encode("utf-8")).hexdigest()[:12]
            tag = "_".join(tag_parts[:4] + [f"cfg={config_digest}", f"run={run}"])
        base_ckpt_path = ckpt_dir / f"{tag}_base.pth"
        xgen_path = ckpt_dir / f"{tag}_xgen.pt"

        random.seed(42+run)
        np.random.seed(42+run)
        torch.manual_seed(42+run)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42+run)

        # ------------------ Train & save base model ------------------
        def build_model():
            in_features = dataset.num_node_features

            if args.model_type == 'GCN':
                model = GCN(in_features, args.hidden_channels, dataset.num_classes)
            elif args.model_type == 'ChebNet':
                model = ChebNet(in_features, args.hidden_channels, dataset.num_classes)
            elif args.model_type == 'GIN':
                model = GIN(in_features, args.hidden_channels, dataset.num_classes)
            elif args.model_type == 'GAT':
                model = GAT(in_features, args.hidden_channels, dataset.num_classes)
            elif args.model_type == 'GraphSAGE':
                model = GraphSAGE(in_features, args.hidden_channels, dataset.num_classes)
            elif args.model_type == 'Graphormer':
                model = Graphormer(in_features, args.hidden_channels, dataset.num_classes)
            elif args.model_type == 'M2MGNN':
                C = args.m2m_num_chunks if args.m2m_num_chunks is not None else dataset.num_classes
                model = M2MGNN(in_features, args.hidden_channels, dataset.num_classes, num_chunks=C)
            else:
                raise ValueError("Unknown model_type")

            return model


        base_model = build_model().to(device)
        opt = torch.optim.Adam(base_model.parameters(), lr=args.lr_model, weight_decay=args.wd_model)

        snap_aux_anchor_idx = None
        snap_normalized_adjacency = None
        snap_aux_target = None
        features_are_binary = bool(
            torch.all((data.x == 0) | (data.x == 1)).item()
        )
        if args.use_snap_aux:
            (
                snap_aux_anchor_idx,
                snap_normalized_adjacency,
                snap_aux_target,
            ) = build_rooted_kernel_reference(
                data.x,
                data.edge_index,
                data.num_nodes,
                num_anchors=args.snap_aux_num_anchors,
                snap_kernel=args.snap_kernel,
                scale_estimator=args.snap_scale,
            )
            print(
                f"Built all-node-to-landmark root-neighbor graph kernel: "
                f"shape={tuple(snap_aux_target.shape)}, "
                f"anchors={snap_aux_anchor_idx.numel()}, "
                f"views=root/neighbor."
            )


        def unpack_out(out):
            # 兼容 out = Tensor 或 out = (Tensor, lreg)
            if isinstance(out, (tuple, list)) and len(out) == 2:
                return out[0], out[1]
            return out, None


        def prediction_distribution_similarity(logits_orig, logits_gen, mask=None):
            prob_orig = F.softmax(logits_orig, dim=1)
            prob_gen = F.softmax(logits_gen, dim=1)
            prob_eps = torch.finfo(prob_orig.dtype).eps

            log_prob_orig = torch.log(prob_orig.clamp_min(prob_eps))
            log_prob_gen = torch.log(prob_gen.clamp_min(prob_eps))
            prob_mid = 0.5 * (prob_orig + prob_gen)
            log_prob_mid = torch.log(prob_mid.clamp_min(prob_eps))

            js_per_node = 0.5 * (
                prob_orig * (log_prob_orig - log_prob_mid)
            ).sum(dim=1) + 0.5 * (
                prob_gen * (log_prob_gen - log_prob_mid)
            ).sum(dim=1)
            js_sim_per_node = (
                1.0 - js_per_node / math.log(2.0)
            ).clamp(0.0, 1.0)

            if mask is not None:
                js_sim_per_node = js_sim_per_node[mask]
            return js_sim_per_node.mean().item()


        def cls_loss_auto(out, y, mask):
            z = out[mask]  # [num_train, num_classes]

            # 判断是否为 log_softmax 输出：每行 logsumexp ≈ 0 且大多数值 <= 0
            with torch.no_grad():
                lse = torch.logsumexp(z, dim=1)
                is_logp = torch.isfinite(lse).all() and torch.allclose(
                    lse, torch.zeros_like(lse), atol=1e-3, rtol=1e-3
                ) and (z.max().item() <= 1e-3)

            if is_logp:
                return F.nll_loss(z, y[mask])  # 输入是 log-prob
            else:
                return F.cross_entropy(z, y[mask])  # 输入是 raw logits


        def train_base(epoch):
            base_model.train()
            opt.zero_grad()

            out = base_model(data)
            logp, lreg = unpack_out(out)

            main_loss = cls_loss_auto(logp, data.y, data.train_mask)
            snap_aux_reg = main_loss.new_tensor(0.0)
            weighted_snap_loss = main_loss.new_tensor(0.0)
            sensitivity_reg = main_loss.new_tensor(0.0)
            sensitivity_kernel_gap = 0.0
            sensitivity_hidden_gap = 0.0
            pcgrad_cos = 0.0
            pcgrad_projected = False
            snap_step = bool(
                args.use_snap_aux
                and epoch % args.snap_kernel_interval == 0
                and (args.snap_aux_lam > 0 or args.use_snap_sensitivity)
            )

            if snap_step:
                h_snap = base_model(data, return_first_layer=True)
                hidden_kernel = rooted_neighborhood_kernel(
                    h_snap,
                    snap_normalized_adjacency,
                    snap_aux_anchor_idx,
                )
                snap_aux_reg = F.mse_loss(hidden_kernel, snap_aux_target)
                if args.snap_aux_warmup > 0:
                    warmup = min(1.0, epoch / args.snap_aux_warmup)
                else:
                    warmup = 1.0
                weighted_snap_loss = args.snap_aux_lam * warmup * snap_aux_reg

            if (
                snap_step
                and args.use_snap_sensitivity
                and args.snap_sensitivity_lam > 0
            ):
                with torch.no_grad():
                    perturb_mask = (
                        torch.rand_like(data.x) < args.snap_sensitivity_rate
                    )
                    if features_are_binary:
                        x_view = torch.where(
                            perturb_mask, 1.0 - data.x, data.x
                        )
                    else:
                        x_view = data.x.masked_fill(perturb_mask, 0.0)

                    view_kernel_sample = rooted_neighborhood_kernel(
                        x_view,
                        snap_normalized_adjacency,
                        snap_aux_anchor_idx,
                    )
                    original_kernel_sample = snap_aux_target
                    kernel_denominator = (
                        original_kernel_sample.norm()
                        + view_kernel_sample.norm()
                    ).clamp_min(1e-12)
                    kernel_gap = (
                        2.0
                        * (view_kernel_sample - original_kernel_sample).norm()
                        / kernel_denominator
                    )

                data_view = Data(x=x_view, edge_index=data.edge_index)
                h_view = base_model(data_view, return_first_layer=True)
                # Keep the structured kernel on the input side, but measure
                # sensitivity directly in the first-layer representation.
                # Kernelizing H here would normalize/average away some of the
                # response that this regularizer is intended to preserve.
                h_reference = h_snap.detach()
                hidden_denominator = (
                    h_reference.norm() + h_view.norm()
                ).clamp_min(1e-12)
                hidden_gap = (
                    2.0
                    * (h_view - h_reference).norm()
                    / hidden_denominator
                )
                sensitivity_reg = F.relu(
                    args.snap_sensitivity_margin * kernel_gap - hidden_gap
                )
                if args.snap_aux_warmup > 0:
                    sensitivity_warmup = min(
                        1.0, epoch / args.snap_aux_warmup
                    )
                else:
                    sensitivity_warmup = 1.0
                weighted_snap_loss = weighted_snap_loss + (
                    args.snap_sensitivity_lam
                    * sensitivity_warmup
                    * sensitivity_reg
                )
                sensitivity_kernel_gap = float(kernel_gap.item())
                sensitivity_hidden_gap = float(hidden_gap.detach().item())

            # 只对 M2MGNN 加 Lreg
            if args.model_type == 'M2MGNN' and lreg is not None:
                main_loss = main_loss + args.m2m_lam * lreg

            loss = main_loss + weighted_snap_loss

            if args.snap_aux_pcgrad and weighted_snap_loss.requires_grad:
                trainable_params = [
                    parameter for parameter in base_model.parameters()
                    if parameter.requires_grad
                ]
                main_grads = torch.autograd.grad(
                    main_loss, trainable_params, allow_unused=True
                )
                snap_grads = torch.autograd.grad(
                    weighted_snap_loss, trainable_params, allow_unused=True
                )

                common_grads = [
                    (main_grad, snap_grad)
                    for main_grad, snap_grad in zip(main_grads, snap_grads)
                    if main_grad is not None and snap_grad is not None
                ]
                if common_grads:
                    grad_dot = sum(
                        (main_grad * snap_grad).sum()
                        for main_grad, snap_grad in common_grads
                    )
                    main_norm_sq = sum(
                        main_grad.square().sum()
                        for main_grad, _ in common_grads
                    ).clamp_min(1e-12)
                    snap_norm_sq = sum(
                        snap_grad.square().sum()
                        for _, snap_grad in common_grads
                    ).clamp_min(1e-12)
                    pcgrad_cos = float(
                        (grad_dot / torch.sqrt(main_norm_sq * snap_norm_sq)).item()
                    )
                    pcgrad_projected = bool(grad_dot.item() < 0.0)
                    projection_coeff = (
                        grad_dot / main_norm_sq
                        if pcgrad_projected
                        else grad_dot.new_tensor(0.0)
                    )
                else:
                    projection_coeff = main_loss.new_tensor(0.0)

                for parameter, main_grad, snap_grad in zip(
                    trainable_params, main_grads, snap_grads
                ):
                    if main_grad is None:
                        combined_grad = snap_grad
                    elif snap_grad is None:
                        combined_grad = main_grad
                    elif pcgrad_projected:
                        combined_grad = (
                            main_grad + snap_grad - projection_coeff * main_grad
                        )
                    else:
                        combined_grad = main_grad + snap_grad
                    parameter.grad = combined_grad
            else:
                loss.backward()

            opt.step()
            return (
                float(loss.item()),
                float(snap_aux_reg.item()),
                float(sensitivity_reg.item()),
                sensitivity_kernel_gap,
                sensitivity_hidden_gap,
                pcgrad_cos,
                pcgrad_projected,
                snap_step,
            )


        def test_base():
            base_model.eval()
            out = base_model(data)
            logp, _ = unpack_out(out)

            accs = []
            for mask in [data.train_mask, data.val_mask, data.test_mask]:
                pred = logp[mask].max(1)[1]
                accs.append(pred.eq(data.y[mask]).sum().item() / mask.sum().item())
            return accs


        print(f"Training {args.model_type}...")


        best_loss = float('inf')
        patience_counter = 0
        best_state_dict = None
        best_val_loss = float('inf')


        @torch.no_grad()
        def eval_base_loss():
            """
            计算 train/val/test 的 loss（eval 模式），用于早停监控 val loss。
            注意：这里与 train_base 的目标保持一致：cls loss + (可选) m2m_lam*lreg
            """
            base_model.eval()
            out = base_model(data)
            logp, lreg = unpack_out(out)

            tr_loss = cls_loss_auto(logp, data.y, data.train_mask)
            va_loss = cls_loss_auto(logp, data.y, data.val_mask)
            te_loss = cls_loss_auto(logp, data.y, data.test_mask)

            if args.model_type == 'M2MGNN' and lreg is not None:
                tr_loss = tr_loss + args.m2m_lam * lreg
                va_loss = va_loss + args.m2m_lam * lreg
                te_loss = te_loss + args.m2m_lam * lreg

            return float(tr_loss.item()), float(va_loss.item()), float(te_loss.item())







        for epoch in range(1, args.num_epochs_model + 1):
            (
                train_loss,
                snap_aux_reg,
                sensitivity_reg,
                sensitivity_kernel_gap,
                sensitivity_hidden_gap,
                pcgrad_cos,
                pcgrad_projected,
                snap_step,
            ) = train_base(epoch)
            tr_acc, va_acc, te_acc = test_base()
            tr_loss_eval, va_loss, te_loss_eval = eval_base_loss()

            if epoch % 10 == 0:
                print(
                    f"Epoch {epoch:03d}, "
                    f"TrainLoss={train_loss:.4f}, ValLoss={va_loss:.4f}, "
                    f"SnapAux={snap_aux_reg:.4f}, "
                    f"Sensitivity={sensitivity_reg:.4f}, "
                    f"InputKernelGap={sensitivity_kernel_gap:.4f}, "
                    f"HiddenFeatureGap={sensitivity_hidden_gap:.4f}, "
                    f"KernelStep={int(snap_step)}, "
                    f"PCGradCos={pcgrad_cos:.4f}, PCGradProjected={int(pcgrad_projected)}, "
                    f"TrainAcc={tr_acc:.4f}, ValAcc={va_acc:.4f}, TestAcc={te_acc:.4f}"
                )

            # Early stopping: monitor VAL loss
            if va_loss < best_val_loss:
                best_val_loss = va_loss
                best_state_dict = copy.deepcopy(base_model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= args.patience2:
                print(f"Early stopping at epoch {epoch}. Best Val loss: {best_val_loss:.4f}")
                break

        torch.save(best_state_dict, base_ckpt_path)
        print(f"Saved best model to {base_ckpt_path}")

        print(f"Saved best model (loss={best_val_loss:.4f}) to model_save.pth")

        # ------------------ Generators ------------------

        density_global_X = (data.x != 0).float().mean().item()


        def compute_density_global_A(edge_index: torch.LongTensor, num_nodes: int) -> float:


            edges = torch.stack([edge_index[0], edge_index[1]], dim=1)  # [E, 2]
            edges = torch.sort(edges, dim=1).values  #  (i, j)  i <= j


            edges = edges[edges[:, 0] < edges[:, 1]]  #  i < j
            unique_edges = torch.unique(edges, dim=0)  #


            num_undirected = unique_edges.size(0)  #
            M = num_nodes * (num_nodes - 1) / 2  #

            density_global_A = num_undirected / M
            return float(density_global_A)


        edge_index = data.edge_index  # torch.LongTensor, shape [2, E]
        N = data.num_nodes  # int

        density_global_A = compute_density_global_A(edge_index, N)


        class BinarizeSTE(torch.autograd.Function):
            @staticmethod
            def forward(ctx, input, threshold):
                # input: (M,) in (0,1), threshold: scalar
                return (input >= threshold).float()

            @staticmethod
            def backward(ctx, grad_output):

                return grad_output, None


        class TriangularSTEAdjacency(nn.Module):
            def __init__(self,
                         num_nodes: int,
                         density_global: float,
                         s: float = 10.0,
                         lambda_reg: float = 1e-3,
                         beta_density: float = 1.0):
                super().__init__()
                self.n = num_nodes

                # upper-tri indices
                self.tri_i, self.tri_j = torch.triu_indices(num_nodes, num_nodes, offset=1)
                self.M = self.tri_i.numel()

                # edge logits
                self.logits = nn.Parameter(torch.randn(self.M) * math.sqrt(2.0 / self.M))

                # learnable density (logit-parameterized)
                init = max(1e-6, min(density_global, 1 - 1e-6))
                logit_density = math.log(init / (1.0 - init))
                self.log_density = nn.Parameter(torch.tensor(logit_density, dtype=torch.float32))

                self.s = s
                self.lambda_reg = lambda_reg
                self.beta_density = beta_density

                self.last_margin = None
                self.last_density_reg = None

            def forward(self):
                # edge probabilities
                p = torch.sigmoid(self.s * self.logits)  # (M,)
                density = torch.sigmoid(self.log_density)  # scalar in (0,1)

                # differentiable density regularizer -> gives grad to log_density
                self.last_density_reg = (p.mean() - density).pow(2) * self.beta_density

                # topk discretization (k is discrete; detach density for k)
                k = max(1, int((density.detach().item() * self.M)))

                topk_vals, _ = torch.topk(p, k)
                threshold = topk_vals.min().detach()

                b_hard = BinarizeSTE.apply(p, threshold)
                b = p + (b_hard - p).detach()  # STE for logits

                # optional “make p confident” regularizer
                self.last_margin = torch.mean(p * (1 - p)) * self.lambda_reg

                A = torch.zeros(self.n, self.n, device=p.device)
                A[self.tri_i, self.tri_j] = b
                A[self.tri_j, self.tri_i] = b
                return A

            def reg_loss(self):
                loss = 0.0
                if self.last_margin is not None:
                    loss = loss + self.last_margin
                if self.last_density_reg is not None:
                    loss = loss + self.last_density_reg
                return loss

            @torch.no_grad()
            def inference_adj(self):
                p = torch.sigmoid(self.s * self.logits)
                density = torch.sigmoid(self.log_density)
                k = max(1, int((density.item() * self.M)))
                topk_vals, _ = torch.topk(p, k)
                threshold = topk_vals.min()

                b = (p >= threshold).float()
                A = torch.zeros(self.n, self.n, device=p.device)
                A[self.tri_i, self.tri_j] = b
                A[self.tri_j, self.tri_i] = b
                return A


        class FeatureGenerator_discrete(nn.Module):
            # for Cora, CiteSeer, Squirrel, Chameleon dataset
            # Discrete (0/1) multi-hot generator with:
            #   - topk-by-density binarization (forward)
            #   - STE for logits
            #   - learnable global density via a differentiable regularizer
            def __init__(self, num_nodes, num_features, s=10.0, lambda_reg=1e-3, beta_density=1.0):
                super().__init__()

                # logits initialized around data feature statistics
                self.logits = nn.Parameter(
                    mean.repeat(num_nodes, 1) + std.repeat(num_nodes, 1)
                    * torch.randn(num_nodes, num_features, device=mean.device)
                )

                # learnable global density (logit-parameterized)
                init = torch.clamp(torch.tensor(density_global_X, device=mean.device), 1e-6, 1 - 1e-6)
                self.log_density = nn.Parameter(torch.log(init / (1 - init)))

                self.s = s
                self.lambda_reg = lambda_reg
                self.beta_density = beta_density

                self.last_margin = None
                self.last_density_reg = None

            def forward(self):
                # probabilities in (0,1)
                p = torch.sigmoid(self.s * self.logits)

                # learnable target density in (0,1)
                density = torch.sigmoid(self.log_density)

                # differentiable density regularizer -> gives gradient to log_density
                self.last_density_reg = (p.mean() - density).pow(2) * self.beta_density

                # topk-by-density binarization (k is discrete; detach for stability)
                flat = p.view(-1)
                k = max(1, int(density.detach().item() * flat.numel()))
                topk_vals, _ = torch.topk(flat, k)
                threshold = topk_vals.min().detach()

                # hard mask + STE
                b_hard = (p >= threshold).float()
                b = p + (b_hard - p).detach()

                # encourage confident probabilities
                self.last_margin = torch.mean(p * (1 - p)) * self.lambda_reg
                return b

            def reg_loss(self):
                loss = 0.0
                if self.last_margin is not None:
                    loss = loss + self.last_margin
                if self.last_density_reg is not None:
                    loss = loss + self.last_density_reg
                return loss

            def discretize(self, p: torch.Tensor) -> torch.Tensor:
                # topk-by-density hard binarization for inference/evaluation
                flat = p.view(-1)
                density = torch.sigmoid(self.log_density).item()
                k = max(1, int(density * flat.numel()))
                threshold = torch.topk(flat, k).values.min()
                return (p >= threshold).float()

            @torch.no_grad()
            def inference_feat_topk(self) -> torch.Tensor:
                p = torch.sigmoid(self.s * self.logits)
                return self.discretize(p)


        class FeatureGenerator_QAT(nn.Module):
            """
            Quantization-Aware (0/1) multi-hot generator:
            forward uses hard binary features to compute loss;
            backward uses sigmoid probabilities via STE.
            """

            def __init__(self, num_nodes, num_features, s=1.0, thr=0.5, lambda_bin=1e-4):
                super().__init__()
                self.logits = nn.Parameter(torch.zeros(num_nodes, num_features))
                self.s = s  # will be annealed upward
                self.thr = thr  # fixed threshold; can also make it learnable if needed
                self.lambda_bin = lambda_bin
                self.last_reg = None

            def forward(self):
                # probabilities in (0,1)
                p = torch.sigmoid(self.s * self.logits)

                # hard binary for forward
                b_hard = (p >= self.thr).float()

                # STE: forward = b_hard, backward = p
                x = b_hard + (p - p.detach())

                # encourage p to be close to {0,1} so STE is reliable
                self.last_reg = (p * (1 - p)).mean() * self.lambda_bin

                return x

            @torch.no_grad()
            def hard(self):
                p = torch.sigmoid(self.s * self.logits)
                return (p >= self.thr).float()


        class FeatureGenerator_Continuous(nn.Module):
            # Continuous feature generator (for any dataset, not only PubMed)
            # Provides the SAME interface as the discrete generator:
            #   - reg_loss(): returns a zero tensor (no regularizer by default)
            #   - inference_feat_topk(): for evaluation, returns the continuous features
            def __init__(self, num_nodes, feat_dim):
                super().__init__()
                init_noise = mean + std * torch.randn_like(data.x)
                self.param = nn.Parameter(init_noise)

            def forward(self):
                # continuous features
                return F.relu(self.param)

            def reg_loss(self):
                # Keep training code unchanged: always callable and returns a tensor on correct device
                return self.param.new_tensor(0.0)

            @torch.no_grad()
            def inference_feat_topk(self):
                # Keep evaluation code unchanged: it expects inference_feat_topk()
                # For continuous generator, just return continuous features (detached)
                return self.forward().detach()


        # ------------------ Load fixed model & compute real target ------------------
        fixed = build_model()
        fixed.load_state_dict(torch.load(base_ckpt_path, map_location=device))
        fixed = fixed.to(device).eval()
        for parameter in fixed.parameters():
            parameter.requires_grad_(False)




        def get_target(model, x, ei, ew, layer):

            if isinstance(model, Graphormer):
                data_tmp = Data(x=x, edge_index=ei).to(x.device)
                if layer == 1:
                    return model(data_tmp, edge_weight=ew, return_first_layer=True)
                return model(data_tmp, edge_weight=ew)

            # --- IMPORTANT: For M2MGNN, use the model's own forward path to keep consistency
            # with fixed(data) used in Prediction match ratio evaluation.
            if isinstance(model, M2MGNN):
                data_tmp = Data(x=x, edge_index=ei).to(x.device)

                if layer == 1:
                    # Return first-layer representation from the model's forward path
                    # (includes the same LN/Dropout/residual logic as used in forward).
                    h1 = model(data_tmp, edge_weight=ew, return_first_layer=True)
                    return h1
                else:
                    logits, _ = model(data_tmp, edge_weight=ew)
                    return F.log_softmax(logits, dim=1)

            # --- Original logic for other models (unchanged semantics)
            if layer == 1:
                h = model.conv1(x, ei, edge_weight=ew) if isinstance(model, (GCN, ChebNet)) else model.conv1(x, ei)
                return F.relu(h)
            else:
                h1 = model.conv1(x, ei, edge_weight=ew) if isinstance(model, (GCN, ChebNet)) else model.conv1(x, ei)
                h1 = F.relu(h1)
                h1 = F.dropout(h1, training=False)  # keep your original behavior

                h2 = model.conv2(h1, ei, edge_weight=ew) if isinstance(model, (GCN, ChebNet)) else model.conv2(h1, ei)
                return F.log_softmax(h2, dim=1)


        with torch.no_grad():
            H_real = get_target(fixed, data.x, data.edge_index, None, args.target_layer)

        # ------------------ Init & train generator ------------------
        if args.gen_mode in ['adj', 'both']:
            genG = TriangularSTEAdjacency(data.num_nodes,density_global_A).to(device)
        if args.gen_mode in ['feat', 'both']:
            if args.feat_gen_type == 'dis':
                featG = FeatureGenerator_discrete(data.num_nodes, dataset.num_node_features).to(device)
            else:
                featG = FeatureGenerator_Continuous(data.num_nodes, dataset.num_node_features).to(device)


        params = []
        if   args.gen_mode == 'adj':
            params = list(genG.parameters())
        elif args.gen_mode == 'feat':
            params = list(featG.parameters())
        elif args.gen_mode == 'both':
            params = list(genG.parameters()) + list(featG.parameters())

        optG = torch.optim.Adam(params, lr=args.lr_gen)

        print("Training generator...")

        best_loss = float('inf')
        best_x_in = None
        best_A = None
        best_ei = None
        best_ew = None
        best_gen_state = None
        best_feat_state = None
        no_improve_count = 0


        for epoch in range(1, args.num_epochs_gen + 1):
            optG.zero_grad()


            if args.gen_mode == 'adj':
                A = genG()
                ei, ew = dense_to_sparse(A)
                x_in = data.x
            elif args.gen_mode == 'feat':
                ei, ew = data.edge_index, None
                x_in = featG()
            else:  # 'both'
                A = genG()
                ei, ew = dense_to_sparse(A)
                x_in = featG()

            H_gen = get_target(fixed, x_in, ei, ew, args.target_layer)

            # 1) 基础损失（不含正则）
            loss_base = torch.norm(H_gen - H_real) / torch.norm(H_real)

            # 2) 各项正则（保证都是 tensor，便于 .backward() 与 .item()）
            reg_adj = loss_base.new_tensor(0.0)
            reg_feat = loss_base.new_tensor(0.0)

            if args.gen_mode in ['adj', 'both']:
                reg_adj = genG.reg_loss()
            if args.gen_mode in ['feat', 'both']:
                reg_feat = featG.reg_loss()

            # 3) 总损失（含正则）
            lossG = loss_base + reg_adj + reg_feat

            lossG.backward()

            if lossG.item() < best_loss:
                best_loss = lossG.item()
                best_x_in = x_in.clone().detach()
                if args.gen_mode in ['feat', 'both']:
                    best_feat_state = copy.deepcopy(featG.state_dict())
                if args.gen_mode in ['adj', 'both']:
                    best_A = A.clone().detach()

                    best_ei, best_ew = ei, ew
                if args.gen_mode in ['adj', 'both']:
                    best_gen_state = copy.deepcopy(genG.state_dict())
                no_improve_count = 0
            else:
                no_improve_count += 1

            # Step only after checkpointing so best_loss and the saved generator
            # parameters describe the same forward pass.
            optG.step()


            if epoch % 10 == 0:
                print(
                    f"Gen Epoch {epoch:03d}, "
                    f"Loss_base={loss_base.item():.4f}, "
                    f"Reg_adj={reg_adj.item():.4f}, Reg_feat={reg_feat.item():.4f}, "
                    f"Loss_total={lossG.item():.4f} "
                    f"(best={best_loss:.4f}, no_improve={no_improve_count})"
                )

            if no_improve_count >= args.patience1:
                print(f"Early stopping at epoch {epoch} "
                      f"(no improvement in last {args.patience1} epochs).")
                break


        # Restore best generator weights for evaluation/inference
        if best_gen_state is not None and args.gen_mode in ['adj', 'both']:
            genG.load_state_dict(best_gen_state)
        if best_feat_state is not None and args.gen_mode in ['feat', 'both']:
            featG.load_state_dict(best_feat_state)

        print(f"Training finished. Best loss={best_loss:.4f}.")

        if args.gen_mode == 'adj':
            A = best_A
            ei, ew = best_ei, best_ew
            x_in = data.x
        elif args.gen_mode == 'feat':
            ei, ew = data.edge_index, None
            x_in = best_x_in
        else:  # 'both'
            A = best_A
            ei, ew = best_ei, best_ew
            x_in = best_x_in






        # ------------------ Evaluation ------------------
        f_sim = None
        f_sim_test = None
        adj_cos = None
        adj_cos_test = None


        def to_nx(ei, num):
            G = nx.Graph()
            G.add_nodes_from(range(num))
            G.add_edges_from(ei.t().cpu().tolist())
            return G


        def edge_index_to_upper_vec(edge_index: torch.LongTensor, num_nodes: int, device) -> torch.Tensor:
            # 把无向图的边集映射到上三角向量（长度 M=n(n-1)/2），有边置1
            u = edge_index[0]
            v = edge_index[1]
            a = torch.minimum(u, v)
            b = torch.maximum(u, v)
            mask = a < b
            a = a[mask]
            b = b[mask]

            pairs = torch.stack([a, b], dim=1)
            pairs = torch.unique(pairs, dim=0)  # 去重（避免双向边重复）
            a = pairs[:, 0].long()
            b = pairs[:, 1].long()

            n = num_nodes
            M = n * (n - 1) // 2

            # 上三角线性索引：prefix(i)=sum_{r< i}(n-r-1)=i*(n-1)-i*(i-1)/2
            idx = a * (n - 1) - (a * (a - 1) // 2) + (b - a - 1)
            vec = torch.zeros(M, device=device)
            vec[idx] = 1.0
            return vec

        def edge_index_to_masked_upper_vec(edge_index, node_mask, device):
            node_mask = node_mask.bool()
            selected = torch.where(node_mask)[0]
            n = int(selected.numel())
            if n < 2:
                return None

            old_to_new = torch.full(
                (node_mask.numel(),), -1, dtype=torch.long, device=device
            )
            old_to_new[selected] = torch.arange(n, device=device)

            row, col = edge_index[0], edge_index[1]
            keep = node_mask[row] & node_mask[col] & (row != col)
            if keep.sum().item() == 0:
                return torch.zeros(n * (n - 1) // 2, device=device)

            a = old_to_new[row[keep]]
            b = old_to_new[col[keep]]
            lo = torch.minimum(a, b)
            hi = torch.maximum(a, b)
            keep_upper = lo < hi
            lo, hi = lo[keep_upper], hi[keep_upper]

            M = n * (n - 1) // 2
            idx = lo * (n - 1) - (lo * (lo - 1) // 2) + (hi - lo - 1)
            vec = torch.zeros(M, device=device)
            vec[idx] = 1.0
            return vec


        realG = to_nx(data.edge_index, data.num_nodes)
        if args.gen_mode in ['adj', 'both']:
            A_bin = genG.inference_adj()  # topk by learned density
            ei2, _ = dense_to_sparse(A_bin)
            genNx = to_nx(ei2, data.num_nodes)

        else:
            genNx = realG

        # Adj cosine sim on upper-tri vector (only meaningful for adj/both)
        if args.gen_mode in ['adj', 'both']:
            real_upper = edge_index_to_upper_vec(data.edge_index, data.num_nodes, device)
            gen_upper = edge_index_to_upper_vec(ei2, data.num_nodes, device)
            adj_cos = F.cosine_similarity(real_upper, gen_upper, dim=0, eps=1e-12).item()
            real_upper_test = edge_index_to_masked_upper_vec(data.edge_index, data.test_mask, device)
            gen_upper_test = edge_index_to_masked_upper_vec(ei2, data.test_mask, device)
            if real_upper_test is not None and gen_upper_test is not None:
                adj_cos_test = F.cosine_similarity(
                    real_upper_test, gen_upper_test, dim=0, eps=1e-12
                ).item()
                adj_sims_test.append(adj_cos_test)
            adj_cos_test_msg = "nan" if adj_cos_test is None else f"{adj_cos_test:.4f}"
            print(
                f"Structure similarity [cosine] - "
                f"All nodes: adj_upper={adj_cos:.4f}; "
                f"Test nodes induced: adj_upper={adj_cos_test_msg}"
            )
            adj_sims.append(adj_cos)

        if args.gen_mode in ['feat', 'both']:

            # Hard (0/1) features for evaluation: topk by learned density
            x_eval = featG.inference_feat_topk()

            ei, ew = data.edge_index, None;
            with torch.no_grad():
                H_gen = get_target(fixed, x_eval, ei, ew, args.target_layer)
                final_repr_loss = torch.norm(H_gen - H_real) / torch.norm(H_real)
            print(
                f"Final selected metamer layer-{args.target_layer} relative loss = "
                f"{final_repr_loss.item():.4f}"
            )
            torch.save(x_eval, xgen_path)
            print(f"Saved generated features to {xgen_path}")

            v1 = x_eval.view(x_eval.size(0), -1)
            v2 = data.x.view(data.x.size(0), -1)

            # (1) Cosine similarity mapped to [0,1]
            cos_sims = F.cosine_similarity(v1, v2, dim=1)  # [-1, 1]
            cos_sim_mean = cos_sims.mean().item()
            cos_sim_test_mean = cos_sims[data.test_mask.bool()].mean().item()

            # (2) RBF / Gaussian similarity in (0,1]
            # Per-node squared L2 distance
            d2 = (v1 - v2).pow(2).sum(dim=1)  # [num_nodes]

            # Self-tuned bandwidth: sigma^2 = mean(d2) (robust, no extra hyperparam)
            eps = 1e-12
            sigma2 = d2.detach().mean().clamp_min(eps)

            rbf_sims = torch.exp(-d2 / (2.0 * sigma2))  # (0, 1]
            rbf_sim_mean = rbf_sims.mean().item()
            rbf_sim_test_mean = rbf_sims[data.test_mask.bool()].mean().item()
            print(
                f"Feature similarity - "
                f"All nodes: cosine={cos_sim_mean:.4f}, rbf={rbf_sim_mean:.4f}; "
                f"Test nodes: cosine={cos_sim_test_mean:.4f}, rbf={rbf_sim_test_mean:.4f}"
            )

            # Choose which one to use downstream as "f_sim"
            f_sim = cos_sim_mean
            f_sim_test = cos_sim_test_mean
            cosine_sims.append(f_sim)
            cosine_sims_test.append(f_sim_test)
            rbf_sims_all.append(rbf_sim_mean)
            rbf_sims_test.append(rbf_sim_test_mean)

        with torch.no_grad():
            out = fixed(data)
            logits_orig, _ = unpack_out(out)
            pred_orig = logits_orig.argmax(dim=1)

            # metamer input (统一三种模式)
            if args.gen_mode == 'adj':
                x_gen, ei_gen = data.x, ei2
            elif args.gen_mode == 'feat':
                x_gen, ei_gen = x_eval, data.edge_index
            else:  # 'both'
                x_gen, ei_gen = x_eval, ei2

            data_gen = Data(x=x_gen, edge_index=ei_gen).to(device)
            out = fixed(data_gen)
            logits_gen, _ = unpack_out(out)
            pred_gen = logits_gen.argmax(dim=1)

            if args.use_snap_aux:
                # Diagnostic only; this is not part of the metamer objective.
                meta_normalized_adjacency = build_normalized_adjacency(
                    data_gen.edge_index,
                    data_gen.num_nodes,
                    dtype=torch.float32,
                )
                # Keep using the landmarks selected once from the original
                # training input. No perturbed or metamer view reselects them.
                orig_snap_target = snap_aux_target
                meta_snap_target = rooted_neighborhood_kernel(
                    data_gen.x,
                    meta_normalized_adjacency,
                    snap_aux_anchor_idx,
                )
                h_orig_aux = get_target(
                    fixed, data.x, data.edge_index, None, layer=1
                )
                h_meta_aux = get_target(
                    fixed, data_gen.x, data_gen.edge_index, None, layer=1
                )
                orig_hidden_kernel = rooted_neighborhood_kernel(
                    h_orig_aux,
                    snap_normalized_adjacency,
                    snap_aux_anchor_idx,
                )
                meta_hidden_kernel = rooted_neighborhood_kernel(
                    h_meta_aux,
                    meta_normalized_adjacency,
                    snap_aux_anchor_idx,
                )
                orig_aux_error = F.mse_loss(orig_hidden_kernel, orig_snap_target)
                meta_aux_error = F.mse_loss(meta_hidden_kernel, meta_snap_target)
                print(
                    f"SNAP root-neighbor graph-kernel self-alignment "
                    f"(root/neighbor, fixed landmark nodes): "
                    f"MSE={orig_aux_error.item():.6f} (orig), "
                    f"{meta_aux_error.item():.6f} (metamer)"
                )


            js_sim_all = prediction_distribution_similarity(logits_orig, logits_gen)
            js_sim_test = prediction_distribution_similarity(
                logits_orig, logits_gen, data.test_mask
            )
            match_ratio = pred_orig.eq(pred_gen).float().mean().item()
            test_match_ratio = pred_orig[data.test_mask].eq(
                pred_gen[data.test_mask]
            ).float().mean().item()
            logprob_rel_l2 = (
                torch.norm(logits_gen - logits_orig)
                / torch.norm(logits_orig).clamp_min(1e-12)
            ).item()

            match_ratios.append(match_ratio)
            match_ratios_test.append(test_match_ratio)
            js_sims.append(js_sim_all)
            js_sims_test.append(js_sim_test)

            # 选择用于 score 的相似度
            if args.gen_mode == 'feat':
                sim_for_score = f_sim
                sim_for_score_test = f_sim_test
            elif args.gen_mode == 'adj':
                sim_for_score = adj_cos
                sim_for_score_test = adj_cos_test if adj_cos_test is not None else adj_cos
            else:  # 'both'
                sim_for_score = 0.5 * (f_sim + adj_cos)
                adj_score_test = adj_cos_test if adj_cos_test is not None else adj_cos
                sim_for_score_test = 0.5 * (f_sim_test + adj_score_test)

            tt = sim_for_score * js_sim_all + (1 - sim_for_score) * (1 - js_sim_all)
            tt_test = (
                sim_for_score_test * js_sim_test
                + (1 - sim_for_score_test) * (1 - js_sim_test)
            )
            Sorce.append(tt)
            Sorce_test.append(tt_test)

            print(
                f"Prediction distribution similarity [0,1] - "
                f"All: JS_SIM={js_sim_all:.6f}; "
                f"Test: JS_SIM={js_sim_test:.6f}"
            )
            print(
                f"Prediction match ratio - "
                f"All nodes: {match_ratio:.4f} (~{match_ratio * 100:.2f}%); "
                f"Test nodes: {test_match_ratio:.4f} (~{test_match_ratio * 100:.2f}%)"
            )
            print(
                f"Score (JS_SIM consistency) - "
                f"All nodes: {tt:.4f}; "
                f"Test nodes: {tt_test:.4f}; "
                f"log-prob relative L2={logprob_rel_l2:.4f}"
            )

            data_x_np = data.x.cpu().numpy()[:100, :100]
            x_gen_np = x_gen.cpu().numpy()[:100, :100]

            # 6.  data.x
            plt.figure(figsize=(8, 6))
            plt.imshow(data_x_np, aspect='auto')
            plt.title('Heatmap of data.x (Original Features)')
            plt.xlabel('Features')
            plt.ylabel('Nodes')
            plt.colorbar()
            plt.tight_layout()
            plt.savefig('data_x_heatmap.png')
            plt.close()

            # 7. 保存 x_gen 的热图
            plt.figure(figsize=(8, 6))
            plt.imshow(x_gen_np, aspect='auto')
            plt.title('Heatmap of x_gen (Generated Features)')
            plt.xlabel('Features')
            plt.ylabel('Nodes')
            plt.colorbar()
            plt.tight_layout()
            plt.savefig('x_gen_heatmap.png')
            plt.close()

            D = data_x_np[:100, :100] - x_gen_np[:100, :100]

            # 2. 取 |D| 的最大绝对值，用于对称 colorbar
            abs_max = np.max(np.abs(D))

            # 3. 绘制差值热图
            plt.figure(figsize=(8, 6))
            plt.imshow(D, aspect='auto', vmin=-abs_max, vmax=abs_max, cmap='RdBu_r')
            plt.title('Heatmap of Difference (data.x - x_gen)')
            plt.xlabel('Features')
            plt.ylabel('Nodes')
            plt.colorbar(label='Difference Value')
            plt.tight_layout()
            plt.savefig('difference_heatmap.png')
            plt.show()

            # cosine_sims.append(f_sim)
            # match_ratios.append(match_ratio)
            # tt = f_sim*match_ratio+(1-f_sim)*(1-match_ratio)
            # Sorce.append(tt)

        if args.gen_mode in ['adj', 'both']:

            g_real = GrakelGraph(nx.to_dict_of_lists(realG), node_labels={n: "0" for n in realG})
            g_gen  = GrakelGraph(nx.to_dict_of_lists(genNx),  node_labels={n: "0" for n in genNx})
            wl = GraphKernel(kernel=[{"name": "weisfeiler_lehman", "n_iter": 5},
                                      {"name": "vertex_histogram"}], normalize=True)
            K_wl = wl.fit_transform([g_real, g_gen]); sim_wl = K_wl[0,1]
            wl_sims.append(sim_wl)
            print(f"WL (structure-only) sim = {sim_wl:.4f} (~{sim_wl*100:.2f}%)")

            degree_labels_real = {n: str(realG.degree[n]) for n in realG}
            degree_labels_gen = {n: str(genNx.degree[n]) for n in genNx}
            g_real_degree = GrakelGraph(nx.to_dict_of_lists(realG), node_labels=degree_labels_real)
            g_gen_degree = GrakelGraph(nx.to_dict_of_lists(genNx), node_labels=degree_labels_gen)
            wl_degree = GraphKernel(kernel=[{"name": "weisfeiler_lehman", "n_iter": 5},
                                            {"name": "vertex_histogram"}], normalize=True)
            K_wl_degree = wl_degree.fit_transform([g_real_degree, g_gen_degree])
            sim_wl_degree = K_wl_degree[0, 1]
            wl_degree_sims.append(sim_wl_degree)
            print(f"WL (degree-label) sim = {sim_wl_degree:.4f} (~{sim_wl_degree*100:.2f}%)")
            # sp = GraphKernel(kernel=[{"name": "shortest_path"}], normalize=True)
            # K_sp = sp.fit_transform([g_real, g_gen]); sim_sp = K_sp[0,1]
            # print(f"Shortest‐Path sim = {sim_sp:.4f} (~{sim_sp*100:.2f}%)")

    print("\n===== Summary over 5 runs =====")

    if len(cosine_sims) > 0:
        print("Feature cosine sim [All nodes]:   mean={:.4f}, std={:.4f}"
              .format(np.mean(cosine_sims), np.std(cosine_sims)))
        print("Feature cosine sim [Test nodes]:  mean={:.4f}, std={:.4f}"
              .format(np.mean(cosine_sims_test), np.std(cosine_sims_test)))
        print("Feature RBF sim [All nodes]:      mean={:.4f}, std={:.4f}"
              .format(np.mean(rbf_sims_all), np.std(rbf_sims_all)))
        print("Feature RBF sim [Test nodes]:     mean={:.4f}, std={:.4f}"
              .format(np.mean(rbf_sims_test), np.std(rbf_sims_test)))

    if len(adj_sims) > 0:
        print("Adj upper-tri cosine [All nodes]: mean={:.4f}, std={:.4f}"
              .format(np.mean(adj_sims), np.std(adj_sims)))
        if len(adj_sims_test) > 0:
            print("Adj upper-tri cosine [Test induced]: mean={:.4f}, std={:.4f}"
                  .format(np.mean(adj_sims_test), np.std(adj_sims_test)))

    if len(wl_sims) > 0:
        print("WL (structure-only) sim:          mean={:.4f}, std={:.4f}"
              .format(np.mean(wl_sims), np.std(wl_sims)))
        print("WL (degree-label) sim:            mean={:.4f}, std={:.4f}"
              .format(np.mean(wl_degree_sims), np.std(wl_degree_sims)))

    print("Prediction match [All nodes]:     mean={:.4f}, std={:.4f}"
          .format(np.mean(match_ratios), np.std(match_ratios)))
    print("Prediction match [Test nodes]:    mean={:.4f}, std={:.4f}"
          .format(np.mean(match_ratios_test), np.std(match_ratios_test)))
    print("Prediction JS_SIM [All nodes]:    mean={:.4f}, std={:.4f}"
          .format(np.mean(js_sims), np.std(js_sims)))
    print("Prediction JS_SIM [Test nodes]:   mean={:.4f}, std={:.4f}"
          .format(np.mean(js_sims_test), np.std(js_sims_test)))
    print("Score (JS_SIM) [All nodes]:       mean={:.4f}, std={:.4f}"
          .format(np.mean(Sorce), np.std(Sorce)))
    print("Score (JS_SIM) [Test nodes]:      mean={:.4f}, std={:.4f}"
          .format(np.mean(Sorce_test), np.std(Sorce_test)))

