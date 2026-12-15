"""Lorentz graph layers, soft community assignment and pooling."""

import math

import geoopt
import torch
from torch import nn
from torch.nn import functional as F


class Lorentz(geoopt.Lorentz):
    def cinner(self, x, y):
        """All pairwise Minkowski inner products."""
        signed = x.clone()
        signed[..., 0].mul_(-1)
        return signed @ y.transpose(-1, -2)

    def normalize_sum(self, support):
        norm = self.inner(None, support, keepdim=True).abs().clamp_min(1e-8).sqrt()
        return support / norm


def edge_softmax(scores, source, num_nodes):
    """Normalize over the outgoing edges of each node, with native PyTorch ops."""
    maxima = scores.new_full((num_nodes,), -torch.inf)
    maxima.scatter_reduce_(0, source, scores, reduce="amax", include_self=True)
    weights = (scores - maxima[source]).exp()
    totals = scores.new_zeros(num_nodes).scatter_add_(0, source, weights)
    return weights / totals[source]


def gumbel_softmax(logits, temperature):
    # Preserve the CPU sampling stream, including during index extraction.
    u = torch.rand(logits.size())
    noise = -torch.log(-torch.log(u + 1e-20) + 1e-20)
    return F.softmax((logits + noise.to(logits.device)) / temperature, dim=-1)


class LorentzLinear(nn.Module):
    def __init__(self, manifold, in_dim, out_dim, bias=True, dropout=0.1, nonlin=None):
        super().__init__()
        self.manifold = manifold
        self.nonlin = nonlin
        self.weight = nn.Linear(in_dim, out_dim, bias=bias)
        bound = 1.0 / math.sqrt(out_dim)
        nn.init.uniform_(self.weight.weight, -bound, bound)
        with torch.no_grad():
            self.weight.weight[:, 0] = 0
        if bias:
            nn.init.zeros_(self.weight.bias)
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.ones(()) * math.log(10))

    def forward(self, x):
        if self.nonlin is not None:
            x = self.nonlin(x)
        x = self.weight(self.dropout(x))
        space = x[..., 1:]
        time = x[..., :1].sigmoid() * self.scale.exp() + 1.1
        scale = (time * time - 1) / (space * space).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return torch.cat([time, space * scale.sqrt()], dim=-1)


class LorentzAgg(nn.Module):
    def __init__(self, manifold):
        super().__init__()
        self.manifold = manifold

    def forward(self, x, adj):
        return self.manifold.normalize_sum(adj @ x)


class LorentzGraphConvolution(nn.Module):
    def __init__(self, manifold, in_dim, out_dim, dropout):
        super().__init__()
        self.linear = LorentzLinear(manifold, in_dim, out_dim, dropout=dropout, nonlin=F.relu)
        self.agg = LorentzAgg(manifold)

    def forward(self, x, adj):
        return self.agg(self.linear(x), adj)


class LorentzAssignment(nn.Module):
    def __init__(self, manifold, dim, width, temperature):
        super().__init__()
        self.manifold = manifold
        self.assign_linear = nn.Linear(dim, width, bias=False)
        nn.init.xavier_normal_(self.assign_linear.weight)
        self.temperature = temperature
        self.key_linear = LorentzLinear(manifold, dim, dim, bias=False)
        self.query_linear = LorentzLinear(manifold, dim, dim, bias=False)

    def forward(self, x, adj):
        prob = self.assign_linear(self.manifold.logmap0(x)).softmax(-1)
        query = self.query_linear(x)
        key = self.key_linear(x)
        indices = adj.coalesce().indices()
        src, dst = indices
        distances = self.manifold.dist(query[src], key[dst])
        weights = edge_softmax(-distances, src, len(x))
        attention = torch.sparse_coo_tensor(indices, weights, adj.shape, device=x.device)
        prob = attention @ prob
        return gumbel_softmax(torch.log(prob + 1e-6), self.temperature)


class LSENetLayer(nn.Module):
    def __init__(self, manifold, dim, width, temperature):
        super().__init__()
        self.manifold = manifold
        self.assigner = LorentzAssignment(manifold, dim, width, temperature)

    def forward(self, x, adj):
        membership = self.assigner(x, adj)
        parent_x = self.manifold.normalize_sum(membership.T @ x)
        pooled = membership.T @ adj @ membership
        return parent_x, pooled.to_sparse_coo(), membership


class LorentzBoost(nn.Module):
    """Learnable boost used only for virtual graph construction."""

    def __init__(self, in_dim):
        super().__init__()
        self.in_dim = in_dim
        self.beta = nn.Parameter(torch.randn(in_dim - 1) * 0.01)

    def forward(self, x):
        beta = self.beta
        norm_sq = (beta ** 2).sum()
        gamma = 1.0 / torch.sqrt(1.0 - norm_sq + 1e-8)
        transform = torch.eye(self.in_dim, device=x.device)
        transform[0, 0] = gamma
        transform[0, 1:] = -gamma * beta
        transform[1:, 0] = -gamma * beta
        transform[1:, 1:] += (gamma - 1) * torch.outer(beta, beta) / (norm_sq + 1e-8)
        return torch.einsum("ij,...j->...i", transform, x)
