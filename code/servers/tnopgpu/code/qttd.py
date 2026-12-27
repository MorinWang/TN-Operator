"""Quantics tensor trains in D dimensions. Site k carries the k-th most significant bit of all D indices,
fused into one digit in [0, 2^D): digit = sum_a bit_a << (D-1-a). A grid of N^D points needs L = log2 N sites."""
import numpy as np, torch
from qtt import tt_cross, tt_round, tt_eval, tt_params, tt_bonds, sites_nd, dense_nd, tt_svd_sites

def digits_from_idx(idx, L):
    M, D = idx.shape; sh = torch.arange(L-1, -1, -1, device=idx.device)
    w = (1 << torch.arange(D-1, -1, -1, device=idx.device))[None, :, None]
    return ((((idx[:, :, None] >> sh) & 1))*w).sum(1)

def idx_from_digits(dg, D):
    L = dg.shape[1]; sh = torch.arange(L-1, -1, -1, device=dg.device)
    return torch.stack([(((dg >> (D-1-a)) & 1) << sh).sum(1) for a in range(D)], 1)

def to_sites(f): return sites_nd(f)
def from_sites(t, D): return dense_nd(t, D)

def tt_svd_d(f, eps=None, chi=None): return tt_svd_sites(sites_nd(f), eps, chi)

def tt_dense_d(cores, D):
    d = cores[0].shape[1]; T = cores[0].reshape(d, -1)
    for c in cores[1:]: T = (T @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[2])
    return from_sites(T.reshape([d]*len(cores)), D)

def tt_planewave(cores, phases):
    """sum_idx T[idx] * prod_a exp(-i * phases[m,a] * idx_a)  for a batch of M phase vectors (M,D) -> (M,) complex"""
    L = len(cores); D = phases.shape[1]; dev = cores[0].device; d = 2**D; cd = torch.complex128
    bits = torch.stack([((torch.arange(d, device=dev) >> (D-1-a)) & 1) for a in range(D)], 1).double()      # (d, D)
    v = torch.ones(phases.shape[0], 1, dtype=cd, device=dev)
    for k, c in enumerate(cores):
        ph = torch.exp(-1j*(2**(L-1-k))*(phases.double() @ bits.T))                                             # (M, d)
        v = torch.einsum('mr,rsq,ms->mq', v, c.to(cd), ph)
    return v[:, 0]
