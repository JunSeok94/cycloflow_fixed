"""GraphCliff (Kim et al., 2026), the graph encoder GE(G) of Section 3.1 / Appendix C.2: a short-range
GINE filter and a long-range polynomial filter per layer, gated and added back to the input."""
import torch
import torch.nn as nn
from torch_geometric.nn import GINConv


class RMSNorm(nn.Module):
    """Root-mean-square norm with the parameter name (`w`) and eps (1e-6) the released
    checkpoints were trained with. torch gained its own nn.RMSNorm in 2.4, whose parameter
    is `weight` and whose default eps differs; using it would neither load these weights nor
    reproduce their numerics, so this class is used regardless of the torch version."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def normalize_edges(num_nodes, edge_index, edge_weight):
    """Compute D^{-1/2} normalization for graph convolution"""
    src, dst = edge_index
    deg = torch.zeros(num_nodes, device=edge_index.device, dtype=edge_weight.dtype)
    deg = deg.scatter_add_(0, src, edge_weight)
    deg = deg.clamp(min=1e-12)
    d_inv_sqrt = deg.pow(-0.5)
    norm = edge_weight * d_inv_sqrt[src] * d_inv_sqrt[dst]
    return norm

def propagate(x, edge_index, edge_weight_norm):
    """Efficient message passing with normalized edge weights"""
    src, dst = edge_index
    ew = edge_weight_norm.to(x.dtype)
    msg = x[src] * ew.unsqueeze(-1)
    out = torch.zeros_like(x)
    out.index_add_(0, dst, msg)
    return out


class ShortGINE(nn.Module):
    def __init__(self, in_dim, edge_dim, dropout):
        super().__init__()
        # Node MLP
        node_mlp = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim, in_dim)
        )

        # Edge MLP
        edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, in_dim)
        )

        self.conv = GINConv(node_mlp, train_eps=True)
        self.edge_mlp = edge_mlp
        self.dropout = nn.Dropout(dropout)
        self.norm = RMSNorm(in_dim)        # in the released checkpoints (gce.layers.*.short.norm.w); unread

    def forward(self, x, edge_index, edge_attr):
        residual = x
        # Pre-process edge features
        processed_edges = self.edge_mlp(edge_attr)

        # Add edge info to messages
        src, dst = edge_index
        messages = x[src] + processed_edges

        # Manual aggregation (GIN sum)
        out = torch.zeros_like(x)
        out.scatter_add_(0, dst.unsqueeze(-1).expand(-1, x.size(-1)), messages)

        # GIN update: (1 + eps) * x + aggregated
        eps = self.conv.eps
        combined = (1 + eps) * x + out

        # Apply MLP
        out = self.conv.nn(combined)

        out = self.dropout(out) + residual
        return out



class LongPoly(nn.Module):
    def __init__(self, hidden_size, K, groups, dropout):
        super().__init__()
        assert hidden_size % groups == 0, "hidden_size must be divisible by groups"
        self.K = K
        self.groups = groups
        self.group_channels = hidden_size // groups

        # More efficient parameter structure
        self.cheb_coeffs = nn.Parameter(torch.empty(groups, K + 1))
        nn.init.xavier_uniform_(self.cheb_coeffs, gain=0.1)

        # Add learnable scaling and bias per group
        self.group_scale = nn.Parameter(torch.ones(groups))
        self.group_bias = nn.Parameter(torch.zeros(groups))

        # Lightweight normalization and activation
        self.norm = RMSNorm(hidden_size)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()


    def forward(self, x, edge_index, edge_weight_norm):
        N, H = x.shape

        # Efficient Chebyshev computation without storing all polynomials
        x_grouped = x.view(N, self.groups, self.group_channels)
        result = self.cheb_coeffs[:, 0].view(1, -1, 1) * x_grouped  # T_0 term

        T_prev2 = x  # T_0
        T_prev1 = propagate(x, edge_index, edge_weight_norm)  # T_1

        # Add T_1 contribution
        T1_grouped = T_prev1.view(N, self.groups, self.group_channels)
        result += self.cheb_coeffs[:, 1].view(1, -1, 1) * T1_grouped

        # Compute higher order terms on-the-fly
        for k in range(2, self.K + 1):
            T_curr = 2 * propagate(T_prev1, edge_index, edge_weight_norm) - T_prev2
            T_curr_grouped = T_curr.view(N, self.groups, self.group_channels)
            result += self.cheb_coeffs[:, k].view(1, -1, 1) * T_curr_grouped

            # Update for next iteration
            T_prev2, T_prev1 = T_prev1, T_curr

        # Apply group-wise scaling and bias
        result = result * self.group_scale.view(1, -1, 1) + self.group_bias.view(1, -1, 1)

        # Final transformation
        output = result.reshape(N, H)
        return self.dropout(self.activation(self.norm(output)))


# ------------------------------
# Main GraphCliff Filter
# ------------------------------
class GraphCliffFilter(nn.Module):
    def __init__(self, hidden_size, edge_dim, groups, short_dropout, mid_K, long_dropout):
        super().__init__()
        # Normalization layers
        self.pre_norm = nn.LayerNorm(hidden_size)

        # Projection layer
        self.proj = nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        nn.init.xavier_normal_(self.proj.weight, gain=1)
        nn.init.zeros_(self.proj.bias)

        self.short = ShortGINE(3 * hidden_size, edge_dim, short_dropout)
        self.long = LongPoly(hidden_size, K=mid_K, groups=groups, dropout=long_dropout)


    def forward(self, u, edge_index, edge_attr):
        h = self.pre_norm(u)

        z = self.proj(h)  # [N, 3H]

        # Short filter
        z = self.short(z, edge_index, edge_attr)

        # Split for different processing paths
        x2, x1, v = torch.chunk(z, 3, dim=-1)  # each [N, H]

        # Compute edge normalization once
        edge_weight = torch.ones(edge_index.size(1), device=edge_index.device, dtype=x2.dtype)
        edge_norm = normalize_edges(u.size(0), edge_index, edge_weight)

        # Long filter
        mid_out = self.long(x2, edge_index, edge_norm)

        # Gating
        gate = torch.sigmoid(x1)
        y = mid_out * gate + v

        # Residual connection
        z_in = y + u

        return z_in


class GraphCliffEncoder(nn.Module):
    def __init__(self, hidden_size, edge_dim, num_layers, groups, mid_K, short_dropout, long_dropout):
        super().__init__()
        self.layers = nn.ModuleList([
            GraphCliffFilter(hidden_size, edge_dim, groups, short_dropout=short_dropout, mid_K=mid_K,
                             long_dropout=long_dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, edge_index, edge_attr):
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr)
        return x
