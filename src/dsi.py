"""HyseRAG's hyperbolic encoder and differentiable structural entropy objective."""

import torch
from torch import nn

from .lorentz import Lorentz, LorentzBoost, LorentzGraphConvolution, LSENetLayer


def graph_top_k(scores, k):
    indices = scores.topk(min(k + 1, scores.size(1)), dim=-1).indices
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, indices, True)
    mask.fill_diagonal_(False)
    return scores.masked_fill(~mask, 0.0).to_sparse_coo()


class LSENet(nn.Module):
    def __init__(self, manifold, in_dim, cfg):
        super().__init__()
        self.manifold = manifold
        self.height = len(cfg.preset.widths) + 1
        dim = cfg.hid_dim + 1
        self.input_proj = LorentzGraphConvolution(manifold, in_dim + 1, dim, cfg.dropout)
        self.input_proj2 = LorentzGraphConvolution(manifold, dim, dim, cfg.dropout)
        self.layers = nn.ModuleList(
            LSENetLayer(manifold, dim, width, cfg.temperature) for width in cfg.preset.widths
        )

    def embed_leaf(self, x, adj):
        tangent = torch.cat([torch.zeros_like(x[:, :1]), x], dim=1)
        z = self.manifold.expmap0(tangent)
        z = self.input_proj(z, adj)
        return self.input_proj2(z, adj)

    def forward(self, x, adj):
        z = self.embed_leaf(x, adj)
        coords = {self.height: z}
        assignments = {}
        graphs = {self.height: adj}
        # S[k] maps nodes at level k to their parents at level k - 1.
        for i, layer in enumerate(self.layers):
            k = self.height - i
            z, adj, assignments[k] = layer(z, adj)
            coords[k - 1] = z
            graphs[k - 1] = adj
        coords[0] = self.manifold.normalize_sum(z.sum(dim=0, keepdim=True))
        assignments[1] = torch.ones(len(z), 1, device=x.device)
        return coords, assignments, graphs


class DSI(nn.Module):
    def __init__(self, in_dim, cfg):
        super().__init__()
        self.manifold = Lorentz(k=1.0, learnable=False)
        self.encoder = LSENet(self.manifold, in_dim, cfg)
        self.lorentz_proj = LorentzBoost(cfg.hid_dim + 1)
        self.alpha = cfg.alpha
        self.knn = cfg.virtual_knn

    def se_loss(self, x, adj):
        z = self.lorentz_proj(self.encoder.embed_leaf(x, adj))
        logits = 2 + 2 * self.manifold.cinner(z, z)
        virtual = graph_top_k(torch.softmax(logits, dim=-1), self.knn)
        _, assignments, graphs = self.encoder(x, self.alpha * virtual + adj)
        return self._si_loss(assignments, graphs)

    def _si_loss(self, assignments, graphs, eps=1e-6):
        loss = 0
        height = self.encoder.height
        volume = graphs[height].sum()
        for k in range(height, 0, -1):
            adj = graphs[k].to_dense()
            degree = adj.sum(dim=1)
            if k == 1:
                parent_volume = volume
            else:
                parent_degree = graphs[k - 1].to_dense().sum(dim=-1)
                parent_volume = torch.einsum("ij,j->i", assignments[k], parent_degree)
            boundary = degree - adj.diag()
            log_ratio = torch.log2((degree + eps) / (parent_volume + eps))
            loss = loss + torch.sum(boundary * log_ratio)
        return (-1 / volume) * loss
