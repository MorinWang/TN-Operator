"""C1: does the QTT bond saturate with resolution at fixed physics? Same decaying flow at
N = 256..2048, two viscosities; interleaved order. If bonds stay flat while N^2 grows 64x,
the TN state cost is ~log N (the regime where a TN-native operator beats grid NOs)."""
import numpy as np, time
from qtt_tools import ns_decay, to_qtt, tt_bonds, n_params
for nu in (1e-3, 2e-4):
    for N in (256, 512, 1024, 2048):
        t0 = time.time(); f = ns_decay(N, 1, T=2.0, nu=nu, kpeak=6.0)
        for eps in (1e-2, 1e-3):
            b = tt_bonds(to_qtt(f), eps)
            print(f"nu={nu:.0e} N={N:5d} eps={eps:.0e} max {max(b):4d} params {n_params(b,4):8d} ({n_params(b,4)/N**2:.4f} of N^2) bonds {b}  [{time.time()-t0:.0f}s]", flush=True)
