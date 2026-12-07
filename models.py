
from torch_geometric.nn import GCNConv, GINConv, GATConv, SAGEConv,ChebConv
from torch_geometric.nn import TransformerConv
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

try:
    from torch_scatter import scatter_add
except ImportError:
    scatter_add = None


from torch_geometric.utils import scatter, add_remaining_self_loops, remove_self_loops



class M2M2Layer(nn.Module):
    """Official-style M2M2 layer (as in the authors' repository).

    Notes
    -----
    The authors' code uses `row, col = edge_index` and scatters to `row`.
    With PyG's convention (edge_index[0]=src, edge_index[1]=dst), this means
    messages are aggregated to `edge_index[0]`. We keep this behavior to
    mirror the repo as closely as possible.
    """

    def __init__(self, in_feat: int, hid_feat: int, c: int, dropout: float,
                 temperature: float = 1.0, alpha_edge: float = 0.5):
        super().__init__()
        self.lin = nn.Linear(in_feat, hid_feat, bias=False)
        self.att = nn.Linear(hid_feat, c, bias=False)

        self.c = int(c)
        self.dropout = float(dropout)
        self.temperature = float(temperature)
        self.alpha_edge = float(alpha_edge)

        self.reg: Optional[torch.Tensor] = None  # set every forward
        # Unweighted soft chunk assignment from the most recent forward.
        # The M2MGNN-only landmark losses read this tensor after layer 1 so
        # gradients can constrain routing without changing the forward path.
        self.last_assignment: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.lin(x)  # [N, hid_feat]
        row, col = edge_index  # keep repo behavior

        bin_rela = F.relu(self.alpha_edge * x[row] + x[col])
        bin_rela = self.att(bin_rela)  # [E, c]
        bin_rela = F.softmax(bin_rela / self.temperature, dim=1)
        self.last_assignment = bin_rela

        if edge_weight is not None:
            bin_rela = bin_rela * edge_weight.view(-1, 1)

        sqrt_c = torch.sqrt(torch.tensor(float(self.c), device=bin_rela.device, dtype=bin_rela.dtype))
        self.reg = sqrt_c / max(bin_rela.size(0), 1) * torch.linalg.vector_norm(bin_rela.sum(dim=0), ord=2) - 1.0

        x_j = torch.cat([x[col] * bin_rela[:, i].view(-1, 1) for i in range(self.c)], dim=1)
        out = scatter(x_j, row, dim=0, dim_size=x.size(0), reduce="sum")
        return out


class _M2MConv1Wrap(nn.Module):
    """conv1 wrapper that includes the input projection (lin1) and caches ego-feature."""

    def __init__(self, lin1: nn.Linear, norm0: nn.LayerNorm, layer: M2M2Layer, cache: dict,
                 dropout: float, dropout2: float, add_self_loops: bool, remove_self_loop: bool):
        super().__init__()
        self.lin1 = lin1
        self.norm0 = norm0
        self.layer = layer
        self.cache = cache

        self.dropout = float(dropout)
        self.dropout2 = float(dropout2)
        self.add_self_loops = bool(add_self_loops)
        self.remove_self_loop = bool(remove_self_loop)

    def _prep_graph(self, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor]):
        ei, ew = edge_index, edge_weight

        if self.add_self_loops:
            if ew is None:
                ei, _ = add_remaining_self_loops(ei)
            else:
                # 给新增 self-loop 填一个权重（建议 1.0，等价于“无权图加自环”）
                ei, ew = add_remaining_self_loops(ei, edge_attr=ew, fill_value=1.0)

        if self.remove_self_loop:
            if ew is None:
                ei, _ = remove_self_loops(ei)
            else:
                ei, ew = remove_self_loops(ei, edge_attr=ew)

        return ei, ew

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        ei, ew = self._prep_graph(edge_index, edge_weight)

        if self.dropout2 > 0:
            x = F.dropout(x, p=self.dropout2, training=self.training)

        x = F.relu(self.lin1(x))
        x = self.norm0(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        self.cache["ego"] = x
        self.cache["edge_index_prepped"] = ei
        return self.layer(x, ei, edge_weight=ew)


class _M2MConv2Wrap(nn.Module):
    def __init__(self, layer: M2M2Layer, cache: dict, add_self_loops: bool, remove_self_loop: bool):
        super().__init__()
        self.layer = layer
        self.cache = cache
        self.add_self_loops = bool(add_self_loops)
        self.remove_self_loop = bool(remove_self_loop)

    def _prep_graph(self, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor]):
        ei, ew = edge_index, edge_weight

        if self.add_self_loops:
            if ew is None:
                ei, _ = add_remaining_self_loops(ei)
            else:
                ei, ew = add_remaining_self_loops(ei, edge_attr=ew, fill_value=1.0)

        if self.remove_self_loop:
            if ew is None:
                ei, _ = remove_self_loops(ei)
            else:
                ei, ew = remove_self_loops(ei, edge_attr=ew)

        return ei, ew

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        ei, ew = self._prep_graph(edge_index, edge_weight)
        return self.layer(x, ei, edge_weight=ew)


class M2MGNN(nn.Module):
    """Two-layer M2MGNN implementation used by the metamer pipeline."""

    def __init__(self, in_ch: int, hidden_channels: int, out_ch: int,
                 num_chunks: Optional[int] = None,
                 alpha: float = 0.5, beta: float = 0.3, tau: float = 1.5, dropout: float = 0.2,
                 dropout2: float = 0.5, add_self_loops: bool = True, remove_self_loop: bool = False,
                 num_layers: int = 2):
        super().__init__()
        if num_layers != 2:
            raise ValueError("M2MGNN currently supports num_layers=2 only.")

        self.dropout = float(dropout)
        self.dropout2 = float(dropout2)
        self.beta = float(beta)

        self.C = int(num_chunks) if num_chunks is not None else int(out_ch)
        self.hid = int(hidden_channels)
        self.d = self.hid * self.C

        self._cache = {"ego": None, "edge_index_prepped": None}

        self.lin1 = nn.Linear(in_ch, self.d)
        self.norm0 = nn.LayerNorm(self.d)

        self._layer1 = M2M2Layer(self.d, self.hid, self.C, dropout=self.dropout, temperature=tau, alpha_edge=alpha)
        self._layer2 = M2M2Layer(self.d, self.hid, self.C, dropout=self.dropout, temperature=tau, alpha_edge=alpha)

        self.conv1 = _M2MConv1Wrap(
            lin1=self.lin1, norm0=self.norm0, layer=self._layer1, cache=self._cache,
            dropout=self.dropout, dropout2=self.dropout2,
            add_self_loops=add_self_loops, remove_self_loop=remove_self_loop,
        )
        self.conv2 = _M2MConv2Wrap(
            layer=self._layer2, cache=self._cache,
            add_self_loops=add_self_loops, remove_self_loop=remove_self_loop,
        )

        self.norm1 = nn.LayerNorm(self.d)
        self.norm2 = nn.LayerNorm(self.d)

        self.cls = nn.Linear(self.d, out_ch)

        # Optional parameter groups retained for external training code.
        self.params1 = list(self.cls.parameters()) + list(self.lin1.parameters())
        self.params2 = list(self._layer1.parameters()) + list(self._layer2.parameters()) + \
                       list(self.norm0.parameters()) + list(self.norm1.parameters()) + list(self.norm2.parameters())

    def forward(self, data, edge_weight: Optional[torch.Tensor] = None, lam: float = 0.0,
                return_first_layer: bool = False,
                return_pre_norm_first_layer: bool = False):
        self._cache["ego"] = None
        self._cache["edge_index_prepped"] = None

        x, ei = data.x, data.edge_index

        h1_raw = self.conv1(x, ei, edge_weight=edge_weight)
        ego = self._cache.get("ego", None)
        if ego is None:
            raise RuntimeError("Internal error: ego-feature not set by conv1.")

        h1_pre_norm = F.relu(h1_raw)
        if return_pre_norm_first_layer:
            return h1_pre_norm

        h1 = self.norm1(h1_pre_norm)
        h1 = F.dropout(h1, p=self.dropout, training=self.training)
        h1 = (1 - self.beta) * h1 + self.beta * ego

        if return_first_layer:
            return h1

        h2_raw = self.conv2(h1, ei, edge_weight=edge_weight)
        h2 = F.relu(h2_raw)
        h2 = self.norm2(h2)
        h2 = F.dropout(h2, p=self.dropout, training=self.training)
        h2 = (1 - self.beta) * h2 + self.beta * ego

        logits = self.cls(h2)

        regs = []
        if getattr(self._layer1, "reg", None) is not None:
            regs.append(self._layer1.reg)
        if getattr(self._layer2, "reg", None) is not None:
            regs.append(self._layer2.reg)
        lreg = torch.stack(regs).mean() if len(regs) > 0 else torch.tensor(0.0, device=logits.device)

        return logits, lreg



class GCN(nn.Module):
    def __init__(self, in_ch, hid_ch, out_ch):
        super().__init__()
        self.conv1 = GCNConv(in_ch, hid_ch)
        self.conv2 = GCNConv(hid_ch, out_ch)
    def forward(self, data, edge_weight=None, return_first_layer=False,
                return_pre_norm_first_layer=False):
        x, ei = data.x, data.edge_index
        h1 = self.conv1(x, ei, edge_weight=edge_weight)
        h1 = F.relu(h1)
        if return_first_layer:
            return h1
        h1 = F.dropout(h1, training=self.training)
        h2 = self.conv2(h1, ei, edge_weight=edge_weight)
        return F.log_softmax(h2, dim=1)

class ChebNet(nn.Module):
    def __init__(self, in_ch, hid_ch, out_ch, K=3):
        """
        A two-layer Chebyshev GCN.

        Args:
            in_ch (int):  Number of input features per node.
            hid_ch (int): Number of hidden channels.
            out_ch (int): Number of output channels (classes).
            K (int):      Order of the Chebyshev polynomial (default=3).
        """
        super().__init__()
        # ChebConv: K-hop localized spectral filter
        self.conv1 = ChebConv(in_ch, hid_ch, K=K, normalization='sym')
        self.conv2 = ChebConv(hid_ch, out_ch, K=K, normalization='sym')

    # class GCN(torch.nn.Module):
    #     def __init__(self, in_ch, hid_ch, out_ch, alpha1=1.0, alpha2=1.0):
    #         super().__init__()
    #         self.conv1 = GCNConv(in_ch,  hid_ch)
    #         self.conv2 = GCNConv(hid_ch, out_ch)
    #         self.alpha1 = alpha1
    #         self.alpha2 = alpha2
    #
    #
    #         if in_ch != hid_ch:
    #             self.res1 = torch.nn.Linear(in_ch, hid_ch)
    #         else:
    #             self.res1 = None
    #
    #
    #         if hid_ch != out_ch:
    #             self.res2 = torch.nn.Linear(hid_ch, out_ch)
    #         else:
    #             self.res2 = None
    #
    #     def forward(self, data, edge_weight=None, return_first_layer=False):
    #         x, ei = data.x, data.edge_index
    #
    #
    #         h1 = self.conv1(x, ei, edge_weight=edge_weight)
    #         res1 = self.res1(x) if self.res1 is not None else x
    #         h1 = h1 + self.alpha1 * res1
    #         h1 = F.relu(h1)
    #
    #         if return_first_layer:
    #             return h1
    #
    #         h1 = F.dropout(h1, p=0.5, training=self.training)
    #
    #
    #         h2 = self.conv2(h1, ei, edge_weight=edge_weight)
    #         res2 = self.res2(h1) if self.res2 is not None else h1
    #         h2 = h2 + self.alpha2 * res2
    #
    #         return F.log_softmax(h2, dim=1)

    def forward(self, data, edge_weight=None, return_first_layer=False,
                return_pre_norm_first_layer=False):
        """
        Args:
            data:            PyG Data object, expects `data.x` and `data.edge_index`.
            edge_weight:     Optional edge weights (FloatTensor of shape [E]).
            return_first_layer (bool): If True, only returns the output of the first layer.
        """
        x, ei = data.x, data.edge_index
        x = F.dropout(x, p=0.5, training=self.training)
        # 1) First Chebyshev convolution + ReLU
        h1 = self.conv1(x, ei, edge_weight=edge_weight)
        h1 = F.relu(h1)
        if return_first_layer:
            return h1

        # 2) Dropout + second Chebyshev convolution
        h1 = F.dropout(h1, p=0.5, training=self.training)
        h2 = self.conv2(h1, ei, edge_weight=edge_weight)

        # 3) Log-softmax for classification
        return F.log_softmax(h2, dim=1)



# class ChebNet(nn.Module):
#     def __init__(self, in_ch, hid_ch, out_ch, K=3, alpha1=1.0, alpha2=1.0):
#
#         super().__init__()
#         self.conv1 = ChebConv(in_ch,  hid_ch, K=K, normalization='sym')
#         self.conv2 = ChebConv(hid_ch, out_ch, K=K, normalization='sym')
#
#         self.alpha1 = alpha1
#         self.alpha2 = alpha2
#
#
#         if in_ch != hid_ch:
#             self.res1 = nn.Linear(in_ch, hid_ch)
#         else:
#             self.res1 = None
#
#
#         if hid_ch != out_ch:
#             self.res2 = nn.Linear(hid_ch, out_ch)
#         else:
#             self.res2 = None
#
#     def forward(self, data, edge_weight=None, return_first_layer=False):
#         x, ei = data.x, data.edge_index
#
#
#         x0 = F.dropout(x, p=0.5, training=self.training)
#         h1 = self.conv1(x0, ei, edge_weight=edge_weight)
#         res1 = self.res1(x) if self.res1 is not None else x
#         h1 = h1 + self.alpha1 * res1
#         h1 = F.relu(h1)
#
#         if return_first_layer:
#             return h1
#
#
#         h1 = F.dropout(h1, p=0.5, training=self.training)
#         h2 = self.conv2(h1, ei, edge_weight=edge_weight)
#         res2 = self.res2(h1) if self.res2 is not None else h1
#         h2 = h2 + self.alpha2 * res2
#
#         return F.log_softmax(h2, dim=1)

#



class GIN(nn.Module):
    def __init__(self, in_ch, hid_ch, out_ch):
        super().__init__()
        nn1 = nn.Sequential(
            nn.Linear(in_ch, hid_ch),
            nn.ReLU(),
            nn.Linear(hid_ch, hid_ch)
        )
        self.conv1 = GINConv(nn1)
        nn2 = nn.Sequential(
            nn.Linear(hid_ch, hid_ch),
            nn.ReLU(),
            nn.Linear(hid_ch, out_ch)
        )
        self.conv2 = GINConv(nn2)
    def forward(self, data, edge_weight=None, return_first_layer=False,
                return_pre_norm_first_layer=False):
        x, ei = data.x, data.edge_index
        h1 = self.conv1(x, ei); h1 = F.relu(h1)
        if return_first_layer:
            return h1
        h1 = F.dropout(h1, training=self.training)
        h2 = self.conv2(h1, ei)
        return F.log_softmax(h2, dim=1)

# class GIN(nn.Module):
#     def __init__(self, in_ch, hid_ch, out_ch, alpha1=1.0, alpha2=1.0):
#         super().__init__()
#
#         nn1 = nn.Sequential(
#             nn.Linear(in_ch, hid_ch),
#             nn.ReLU(),
#             nn.Linear(hid_ch, hid_ch)
#         )
#         self.conv1 = GINConv(nn1)
#
#         self.res1 = nn.Linear(in_ch, hid_ch) if in_ch != hid_ch else None
#         self.alpha1 = alpha1
#
#
#         nn2 = nn.Sequential(
#             nn.Linear(hid_ch, hid_ch),
#             nn.ReLU(),
#             nn.Linear(hid_ch, out_ch)
#         )
#         self.conv2 = GINConv(nn2)
#
#         self.res2 = nn.Linear(hid_ch, out_ch) if hid_ch != out_ch else None
#         self.alpha2 = alpha2
#
#     def forward(self, data, edge_weight=None, return_first_layer=False):
#         x, edge_index = data.x, data.edge_index
#
#
#         h1 = self.conv1(x, edge_index)
#         r1 = self.res1(x) if self.res1 is not None else x
#         h1 = h1 + self.alpha1 * r1
#         h1 = F.relu(h1)
#         if return_first_layer:
#             return h1
#         h1 = F.dropout(h1, p=0.5, training=self.training)
#
#
#         h2 = self.conv2(h1, edge_index)
#         r2 = self.res2(h1) if self.res2 is not None else h1
#         h2 = h2 + self.alpha2 * r2
#
#         return F.log_softmax(h2, dim=1)

class GAT(nn.Module):
    def __init__(self, in_ch, hid_ch, out_ch):
        super().__init__()
        self.conv1 = GATConv(in_ch, hid_ch, heads=4, concat=True)
        self.conv2 = GATConv(hid_ch * 4, out_ch, heads=1, concat=False)
    def forward(self, data, edge_weight=None, return_first_layer=False,
                return_pre_norm_first_layer=False):
        x, ei = data.x, data.edge_index
        h1 = self.conv1(x, ei); h1 = F.relu(h1)
        if return_first_layer:
            return h1
        h1 = F.dropout(h1, training=self.training)
        h2 = self.conv2(h1, ei)
        return F.log_softmax(h2, dim=1)

# class GAT(torch.nn.Module):
#     def __init__(self, in_ch, hid_ch, out_ch, heads1=8, heads2=1, alpha1=1.0, alpha2=1.0):
#         super().__init__()
#
#         self.conv1 = GATConv(in_ch, hid_ch, heads=heads1, concat=True)
#
#         self.conv2 = GATConv(hid_ch * heads1, out_ch, heads=heads2, concat=False)
#
#         self.alpha1 = alpha1
#         self.alpha2 = alpha2
#
#         self.res1 = torch.nn.Linear(in_ch, hid_ch * heads1) if in_ch != hid_ch * heads1 else None
#         self.res2 = torch.nn.Linear(hid_ch * heads1, out_ch)       if hid_ch * heads1 != out_ch else None
#
#     def forward(self, data, edge_weight=None, return_first_layer=False):
#         x, ei = data.x, data.edge_index
#
#
#         h1 = self.conv1(x, ei)
#         r1 = self.res1(x) if self.res1 is not None else x
#         h1 = h1 + self.alpha1 * r1
#         h1 = F.relu(h1)
#         if return_first_layer:
#             return h1
#         h1 = F.dropout(h1, p=0.5, training=self.training)
#
#
#         h2 = self.conv2(h1, ei)
#         r2 = self.res2(h1) if self.res2 is not None else h1
#         h2 = h2 + self.alpha2 * r2
#
#         return F.log_softmax(h2, dim=1)


class GraphSAGE(nn.Module):
    def __init__(self, in_ch, hid_ch, out_ch):
        super().__init__()
        self.conv1 = SAGEConv(in_ch, hid_ch)
        self.conv2 = SAGEConv(hid_ch, out_ch)
    def forward(self, data, edge_weight=None, return_first_layer=False,
                return_pre_norm_first_layer=False):
        x, ei = data.x, data.edge_index
        h1 = self.conv1(x, ei); h1 = F.relu(h1)
        if return_first_layer:
            return h1
        h1 = F.dropout(h1, training=self.training)
        h2 = self.conv2(h1, ei)
        return F.log_softmax(h2, dim=1)

# class GraphSAGE(nn.Module):
#     def __init__(self, in_ch, hid_ch, out_ch, alpha1=1.0, alpha2=1.0):
#         super().__init__()
#
#         self.conv1 = SAGEConv(in_ch,  hid_ch)
#         self.conv2 = SAGEConv(hid_ch, out_ch)
#
#         self.alpha1 = alpha1
#         self.alpha2 = alpha2
#
#
#         if in_ch != hid_ch:
#             self.res1 = nn.Linear(in_ch, hid_ch)
#         else:
#             self.res1 = None
#
#
#         if hid_ch != out_ch:
#             self.res2 = nn.Linear(hid_ch, out_ch)
#         else:
#             self.res2 = None
#
#     def forward(self, data, edge_weight=None, return_first_layer=False):
#         x, ei = data.x, data.edge_index
#
#
#         h1 = self.conv1(x, ei)
#         res1 = self.res1(x) if self.res1 is not None else x
#         h1 = h1 + self.alpha1 * res1
#         h1 = F.relu(h1)
#
#         if return_first_layer:
#             return h1
#
#         # dropout
#         h1 = F.dropout(h1, p=0.5, training=self.training)
#
#
#         h2 = self.conv2(h1, ei)
#         res2 = self.res2(h1) if self.res2 is not None else h1
#         h2 = h2 + self.alpha2 * res2
#
#
#         return F.log_softmax(h2, dim=1)

class Graphormer(nn.Module):
    def __init__(self, in_ch, hid_ch, out_ch, heads=4):
        super(Graphormer, self).__init__()
        # Transformer-based encoder and decoder layers
        self.conv1 = TransformerConv(in_ch, hid_ch, heads=heads, dropout=0.1)
        self.conv2 = TransformerConv(hid_ch * heads, out_ch, heads=1, concat=False, dropout=0.1)

    @staticmethod
    def _conv_with_edge_weight(conv, x, edge_index, edge_weight):
        if edge_weight is None:
            return conv(x, edge_index)

        if edge_weight.numel() != edge_index.size(1):
            raise ValueError("edge_weight must contain one value per edge")

        def apply_edge_weight(module, _, messages):
            weight = edge_weight.to(device=messages.device, dtype=messages.dtype)
            alpha = getattr(module, "_alpha", None)
            if alpha is None:
                raise RuntimeError("TransformerConv attention weights are unavailable")
            if alpha.dim() == 1:
                alpha = alpha.unsqueeze(-1)

            # Reweight and renormalize attention; the delta form keeps w=1 exact.
            dst = edge_index[1] if module.flow == "source_to_target" else edge_index[0]
            correction = alpha * (weight - 1.0).view(-1, 1)
            normalizer = torch.zeros(
                x.size(0), alpha.size(1), device=messages.device, dtype=messages.dtype
            )
            normalizer.index_add_(0, dst, correction)
            normalizer = (1.0 + normalizer.index_select(0, dst)).clamp_min(
                torch.finfo(messages.dtype).eps
            )

            scale = weight.view(-1, 1) / normalizer
            while scale.dim() < messages.dim():
                scale = scale.unsqueeze(-1)
            return messages * scale

        hook = conv.register_message_forward_hook(apply_edge_weight)
        try:
            return conv(x, edge_index)
        finally:
            hook.remove()

    def forward(self, data, edge_weight=None, return_first_layer=False,
                return_pre_norm_first_layer=False):
        # data.x: node features, data.edge_index: edge list
        x, ei = data.x, data.edge_index
        # First layer
        h1 = self._conv_with_edge_weight(self.conv1, x, ei, edge_weight)
        h1 = F.relu(h1)
        if return_first_layer:
            return h1
        # Dropout
        h1 = F.dropout(h1, training=self.training)
        # Second layer
        h2 = self._conv_with_edge_weight(self.conv2, h1, ei, edge_weight)
        return F.log_softmax(h2, dim=1)




# class Graphormer(torch.nn.Module):
#     def __init__(self, in_ch, hid_ch, out_ch, heads=8, alpha1=0.8, alpha2=0.8):
#         super().__init__()
#         # Transformer-based encoder layers
#         self.conv1 = TransformerConv(in_ch, hid_ch, heads=heads, dropout=0.1)
#         self.conv2 = TransformerConv(hid_ch * heads, out_ch, heads=1,
#                                      concat=False, dropout=0.1)
#         # Residual scaling
#         self.alpha1 = alpha1
#         self.alpha2 = alpha2
#         # Linear projections for residual when dims differ
#         self.res1 = torch.nn.Linear(in_ch, hid_ch * heads) \
#             if in_ch != hid_ch * heads else None
#         self.res2 = torch.nn.Linear(hid_ch * heads, out_ch) \
#             if hid_ch * heads != out_ch else None
#
#     def forward(self, data, edge_weight=None, return_first_layer=False):
#         x, ei = data.x, data.edge_index
#
#         # —— Layer 1: TransformerConv + residual
#         h1 = self.conv1(x, ei)
#         r1 = self.res1(x) if self.res1 is not None else x
#         h1 = F.relu(h1 + self.alpha1 * r1)
#         if return_first_layer:
#             return h1
#         h1 = F.dropout(h1, p=0.5, training=self.training)
#
#         # —— Layer 2: TransformerConv + residual
#         h2 = self.conv2(h1, ei)
#         r2 = self.res2(h1) if self.res2 is not None else h1
#         h2 = h2 + self.alpha2 * r2
#
#         return F.log_softmax(h2, dim=1)

class GraphGAN(nn.Module):
    def __init__(self, in_ch, hid_ch, out_ch):
        super(GraphGAN, self).__init__()
        # Generator: GCNConv to produce node embeddings
        self.gen_conv = GCNConv(in_ch, hid_ch)
        # Discriminator: Linear classifier on edge embeddings (unused in classification)
        self.disc_fc = nn.Linear(hid_ch * 2, 1)
        # Classification head: map embeddings to class logits
        self.cls_fc = nn.Linear(hid_ch, out_ch)

    def discriminate(self, h, edge_index):
        """
        Given node embeddings h and edge_index [2, E],
        compute probability of each edge being real.
        """
        src, dst = edge_index
        hi, hj = h[src], h[dst]
        z = torch.cat([hi, hj], dim=1)
        return torch.sigmoid(self.disc_fc(z))

    def forward(self, data, edge_weight=None, return_embeddings=False):
        """
        data: PyG data object with x and edge_index
        edge_weight: optional edge weights tensor
        return_embeddings: if True, return node embeddings from generator
        Otherwise returns node classification log-probabilities
        """
        x, ei = data.x, data.edge_index
        # Generator step: produce node embeddings
        h = self.gen_conv(x, ei, edge_weight=edge_weight)
        h = F.relu(h)
        if return_embeddings:
            return h
        # Classification
        logits = self.cls_fc(h)
        return F.log_softmax(logits, dim=1)
