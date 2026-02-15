"""
Adaptive Fine-grained Enhancement Module (AFEM).
Paper ref.: Section III-C, Eq. (4): T^s' = f_linear(T^s) + Σ_{i=0}^{G} w_i ⊗ f_linear(T^s)
f_linear = Linear + BN + ReLU. Groups with learnable weights w_i.
"""
import torch
import torch.nn as nn
import math


def _divisible_dim(dim: int, divisor: int) -> int:
    """Smallest dim' >= dim such that dim' % divisor == 0."""
    return ((dim + divisor - 1) // divisor) * divisor


class AFEM(nn.Module):
    """
    Refine raw semantic features T^s with group-wise learnable weights.
    Paper ref.: Eq. (4); Table V (G=32 best).
    If in_dim not divisible by G+1, project to inner_dim that is.
    """

    def __init__(self, in_dim: int, num_groups: int = 32):
        super().__init__()
        self.G = num_groups
        self.in_dim = in_dim
        self.inner_dim = _divisible_dim(in_dim, num_groups + 1)
        self.group_dim = self.inner_dim // (num_groups + 1)
        self.proj_in = nn.Linear(in_dim, self.inner_dim) if in_dim != self.inner_dim else nn.Identity()
        self.proj_out = nn.Linear(self.inner_dim, in_dim) if self.inner_dim != in_dim else nn.Identity()
        self.f_linear = nn.Sequential(
            nn.Linear(self.inner_dim, self.inner_dim),
            nn.BatchNorm1d(self.inner_dim),
            nn.ReLU(inplace=True),
        )
        self.weights = nn.Parameter(torch.zeros(num_groups + 1, self.group_dim))
        nn.init.normal_(self.weights, 0, 1.0)

    def forward(self, t_s: torch.Tensor) -> torch.Tensor:
        """
        t_s: (N, in_dim). Returns T^s' same shape (in_dim).
        """
        h = self.proj_in(t_s)
        out = self.f_linear(h)
        chunks = out.chunk(self.G + 1, dim=1)
        weighted = torch.cat([chunks[i] * self.weights[i] for i in range(self.G + 1)], dim=1)
        return self.proj_out(out + weighted)
