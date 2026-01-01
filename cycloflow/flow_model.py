"""The velocity field (Sections 3.1-3.2; Appendix C.2-C.3), its interpolants (Section 3.3) and the
per-molecule input it reads.

Every heavy atom k carries three internal coordinates, a bond length, a bond angle and a torsion angle
(Eq. 1). In the arrays here row k holds the three that place atom k on the chain of its ancestors
anc[k] = (c, b, a): the length |p_k - p_c|, the angle (p_k, p_c, p_b) with its vertex at c, and the torsion
(p_k, p_c, p_b, p_a) about the bond c-b. The first three ring atoms hold the three seam coordinates that
continue the ring past its last atom (closure.fa_internal)."""
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_adj, to_dense_batch

from cycloflow.constants import (D_MODEL, DELTA_MAX, DIST_EMB_WIDTH, GC_DEPTH, GC_GROUPS,
                                 GC_LONG_DROPOUT, MAX_Z, N_BLOCKS, N_HEADS, PAIR_FEATURE_WIDTH)
from cycloflow.graph_encoder import GraphCliffEncoder


def wrap(a):
    """Map angles to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def interpolate(theta1, t_node):
    """Torsion path of Eq. (5): theta0 ~ U(-pi, pi), the wrapped geodesic to theta1, its velocity."""
    theta0 = torch.empty_like(theta1).uniform_(-np.pi, np.pi)
    dtheta = wrap(theta1 - theta0)
    theta_t = wrap(theta0 + t_node * dtheta)
    return theta_t, dtheta


def abs_interpolate(x1, t_node, mu, sigma):
    """Bond-angle / bond-length path of Eq. (5): x0 ~ N(mu, sigma^2), the straight path, its velocity."""
    x0 = mu + sigma * torch.randn_like(x1)
    v = x1 - x0
    return x0 + t_node * v, v


class SinTime(nn.Module):
    """Sinusoidal embedding e_t of the flow time."""
    def __init__(self, dim): super().__init__(); self.dim = dim
    def forward(self, t):
        h = self.dim // 2
        fr = torch.exp(torch.linspace(0, np.log(1000), h, device=t.device))
        a = t[:, None] * fr[None]
        return torch.cat([torch.sin(a), torch.cos(a)], -1)


class RingTransformer(nn.Module):
    """The atom-level Transformer of DiT blocks (Eqs. 3-4, 9): self-attention over every atom with a
    per-head bias read from the pair's shortest-path distance and bond type, and AdaLN-Zero time
    conditioning. On the macrocycle the shortest path follows the ring, so the two atoms of the closing
    bond are neighbours."""
    def __init__(self, hidden, layers, heads, max_dist, pdim):
        super().__init__()
        self.heads = heads; self.max_dist = max_dist
        self.dist_emb = nn.Embedding(max_dist + 2, pdim)                       # Emb_delta, Eq. (9)
        self.pair_mlp = nn.Sequential(nn.Linear(pdim + 4, pdim), nn.GELU(), nn.Linear(pdim, heads))
        self.attn = nn.ModuleList([nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=0.0)
                                   for _ in range(layers)])
        self.nlayer = layers
        self.n1 = nn.ModuleList([nn.LayerNorm(hidden, elementwise_affine=False) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(hidden, elementwise_affine=False) for _ in range(layers)])
        self.ff = nn.ModuleList([nn.Sequential(nn.Linear(hidden, 4 * hidden), nn.GELU(), nn.Linear(4 * hidden, hidden)) for _ in range(layers)])
        self.adaln = nn.ModuleList([nn.Sequential(nn.SiLU(), nn.Linear(hidden, 6 * hidden)) for _ in range(layers)])  # MLP_l of Eq. (3)
        for m in self.adaln:                                                  # zero-init: every block starts as identity
            nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)

    def graph_dist(self, A):
        """All-pairs shortest-path distance, capped at max_dist + 1 (one bucket for every pair beyond)."""
        B, N, _ = A.shape
        eye = torch.eye(N, device=A.device)[None]
        dist = torch.full((B, N, N), self.max_dist + 1, device=A.device, dtype=torch.long)
        dist[eye.expand(B, -1, -1) > 0] = 0
        dist[A > 0] = 1
        reach = (A + eye).clamp(max=1)
        for k in range(2, self.max_dist + 1):
            reach = (reach @ (A + eye) > 0).float()
            newly = (reach > 0) & (dist > self.max_dist)
            dist[newly] = k
        return dist

    def forward(self, x, mask, A, bondA, t_emb):
        # x [B,N,H], mask [B,N], A [B,N,N] adjacency, bondA [B,N,N,4] bond features, t_emb [B,H]
        B, N, _ = x.shape
        pair = torch.cat([self.dist_emb(self.graph_dist(A)), bondA], -1)
        biasg = self.pair_mlp(pair).permute(0, 3, 1, 2)                       # beta_ij per head, [B,heads,N,N]
        bias = biasg.reshape(B * self.heads, N, N)
        kpm = ~mask
        for i in range(self.nlayer):
            mod = self.adaln[i](t_emb).chunk(6, -1)                           # Eq. (3), each [B,H]
            sa, sca, ga, sf, scf, gf = [m[:, None] for m in mod]
            h = self.n1[i](x) * (1 + sca) + sa                                # Eq. (4), attention sublayer
            a, _ = self.attn[i](h, h, h, attn_mask=bias, key_padding_mask=kpm, need_weights=False)
            x = x + ga * torch.nan_to_num(a)
            h = self.n2[i](x) * (1 + scf) + sf                                # Eq. (4), feed-forward sublayer
            x = x + gf * self.ff[i](h)
        return x


class FAFlowNet(nn.Module):
    """CycloFlow's velocity field: atom embedding (Eq. 2), Transformer trunk, four output heads (C.3)."""
    def __init__(self, hidden=D_MODEL, layers=N_BLOCKS):
        super().__init__()
        self.embed = nn.Embedding(MAX_Z, hidden)                               # Emb(Z_k)
        # W_node of Eq. (8), 11 channels: r_k, s_k, sin tau, cos tau, the five of f_k, alpha, ell.
        self.nodefeat = nn.Linear(2 + 2 + 5 + 1 + 1, hidden)
        self.time = SinTime(hidden)
        # Part of the 32.07M parameters of Appendix C.3 and of the released checkpoints (150 keys), at
        # the place the released model built them, so initialisation draws the same random numbers.
        # forward reads neither: time enters through the trunk's AdaLN (Eq. 3) and bonds through gce_edge.
        self.tproj = nn.Linear(hidden, hidden)
        self.edge_in = nn.Linear(4, hidden)
        self.n_atype = MAX_Z * 8                                     # element x aromatic x in-ring x macrocycle
        self.gce_in = nn.Linear(self.n_atype + 5 + 4, hidden)        # one-hot type, f_k, ring, side, r_k, s_k: 329
        self.gce_edge = nn.Linear(4, hidden)
        self.gce = GraphCliffEncoder(hidden, edge_dim=hidden, num_layers=GC_DEPTH, groups=GC_GROUPS,
                                     mid_K=PAIR_FEATURE_WIDTH, short_dropout=0.0, long_dropout=GC_LONG_DROPOUT)
        self.gce_out = nn.Linear(hidden, hidden)                     # W_ge
        nn.init.zeros_(self.gce_out.weight); nn.init.zeros_(self.gce_out.bias)
        self.enc = RingTransformer(hidden, layers, heads=N_HEADS, max_dist=DELTA_MAX, pdim=DIST_EMB_WIDTH)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))       # torsion velocity
        self.head_ang = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))  # bond-angle velocity
        self.head_len = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))  # bond-length velocity
        self.head_rigdih = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))  # q_k

    def graph_embedding(self, data):
        """W_ge GE(G) of Eq. (2) for every atom of `data`. It reads the graph alone -- no internal
        coordinate and no flow time -- so the sampler computes it once per molecule (Appendix C.2)."""
        s_k = torch.zeros_like(data.is_rot)                    # closure flag s_k, held at zero (C.2)
        isr = data.is_ring
        nf_ = data.node_feat
        aid = (data.x.long() * 8 + (nf_[:, 1] > 0.5).long() * 4
               + (nf_[:, 2] > 0.5).long() * 2 + (isr > 0.5).long())
        oh = torch.zeros(aid.shape[0], self.n_atype, device=nf_.device, dtype=nf_.dtype)
        oh.scatter_(1, aid.clamp_(0, self.n_atype - 1).unsqueeze(-1), 1.0)
        g = self.gce_in(torch.cat([oh, nf_, isr.unsqueeze(-1), (1.0 - isr).unsqueeze(-1),
                                   data.is_rot.unsqueeze(-1), s_k.unsqueeze(-1)], -1))
        return self.gce_out(self.gce(g, data.edge_index, self.gce_edge(data.edge_attr)))

    def forward(self, data, theta, delta, t, length, ge=None):
        """Velocities of the torsion, bond angle and bond length, and q_k, at every atom. `ge` is
        graph_embedding(data) when the caller already has it; training leaves it to be computed here."""
        s_k = torch.zeros_like(data.is_rot)                    # closure flag s_k, held at zero (C.2)
        flags = [data.is_rot, s_k]
        s, c = torch.sin(theta), torch.cos(theta)
        keep = (data.is_rot > 0.5).float()                     # a rigid torsion's value is not an input
        s = s * keep; c = c * keep
        flags += [s, c]
        parts = [torch.stack(flags, -1), data.node_feat, delta.unsqueeze(-1)]
        parts.append(length.unsqueeze(-1))
        x = self.embed(data.x) + self.nodefeat(torch.cat(parts, -1))
        x = x + (self.graph_embedding(data) if ge is None else ge)
        xd, mask = to_dense_batch(x, data.batch)               # [B,N,H], [B,N]
        N = xd.shape[1]
        A = to_dense_adj(data.edge_index, data.batch, max_num_nodes=N)              # [B,N,N] adjacency
        bondA = to_dense_adj(data.edge_index, data.batch, edge_attr=data.edge_attr, max_num_nodes=N)  # [B,N,N,4]
        t_emb = self.time(t)
        xd = self.enc(xd, mask, A, bondA, t_emb)
        x = xd[mask]                                           # back to flat [total atoms, H]
        outs = [self.head(x).squeeze(-1), self.head_ang(x).squeeze(-1)]
        outs.append(self.head_len(x).squeeze(-1))
        outs.append(self.head_rigdih(x))                       # [atoms, 2]: q_k = (sin, cos) of a rigid torsion
        return tuple(outs)


def graph_data(m):
    """What the network reads about molecule m besides the state x_t and t: the graph G with its atom
    and bond features and the rotatable flag r_k (Section 3.1). The one builder behind both training
    (make_fa_data) and sampling (make_batch), so the two cannot read different masks. Every internal
    coordinate is generated; the torsions with r_k = 0 are the rigid ones, regressed by the q head."""
    N = m["N"]
    e = m["edges"].astype(np.int64)
    d = Data(x=torch.tensor(m["atomic"].astype(np.int64)),
             edge_index=torch.tensor(np.concatenate([e, e[::-1]], axis=1), dtype=torch.long),
             edge_attr=torch.tensor(np.concatenate([m["edge_feat"], m["edge_feat"]], axis=0),
                                    dtype=torch.float32))
    d.is_rot = torch.tensor(m["rot_atom"].astype(np.float32))
    d.is_rot[0:3] = 1.0                                    # the three seam torsions are transported
    d.node_feat = torch.tensor(m["node_feat"], dtype=torch.float32)
    d.is_ring = (torch.arange(N) < m["n_ring"]).float()    # ring atoms are the first n_ring
    return d


def make_fa_data(m, ci, stage2=False):
    """One training example: molecule m's graph plus reference conformer ci as x1 (Section 3.3)."""
    d = graph_data(m)
    d.theta = torch.tensor(m["DIH"][ci], dtype=torch.float32)
    d.theta[0:3] = torch.tensor(m["wrap"][ci][:, 2], dtype=torch.float32)  # seam torsions on the seed atoms
    d.ang_abs = torch.tensor(m["ANG"][ci], dtype=torch.float32)
    d.len_abs = torch.tensor(m["L"][ci], dtype=torch.float32)
    d.ang_abs[0:3] = torch.tensor(m["wrap"][ci][:, 1], dtype=torch.float32)  # seam angles
    d.len_abs[0:3] = torch.tensor(m["wrap"][ci][:, 0], dtype=torch.float32)  # seam lengths
    if stage2:                                                 # the NeRF rebuild of the Eq. (7) term
        d.anc = torch.tensor(m["anc"].astype(np.int64))       # [N,3] local ancestor indices
        seedpos = torch.zeros(m["N"], 3, dtype=torch.float32)
        seedpos[:3] = torch.tensor(m["seed"][ci], dtype=torch.float32)  # this conformer's atoms 0-2
        d.seedpos = seedpos
    return d


def make_batch(m, S, dev):
    """S copies of molecule m's graph, one per conformer to generate; the same builder as training."""
    return Batch.from_data_list([graph_data(m)] * S).to(dev)
