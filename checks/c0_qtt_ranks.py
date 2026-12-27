"""C0: QTT bonds of 2D test fields at N=256: decaying NS vorticity (nu=2e-4, T=3, kpeak=8),
sharp / smoothed circular front, oblique straight front; interleaved vs row-major bit order."""
import numpy as np
from qtt_tools import ns_decay, to_qtt, tt_bonds, n_params
N = 256; x = (np.arange(N)+0.5)/N; X, Y = np.meshgrid(x, x, indexing='ij')
fields = {'NS vorticity (decaying)': ns_decay(N, 0, T=3.0, nu=2e-4, kpeak=8.0),
          'sharp circular front': (np.hypot(X-0.43, Y-0.57) < 0.31).astype(float),
          'circular front, width 2/N': 0.5*(1+np.tanh((0.31-np.hypot(X-0.43, Y-0.57))*N/2)),
          'oblique straight front': ((X*np.cos(0.7)+Y*np.sin(0.7)) < 0.6).astype(float)}
for name, f in fields.items():
    for order, d in (('interleaved', 4), ('row-major', 2)):
        for eps in (1e-2, 1e-3):
            b = tt_bonds(to_qtt(f, order), eps)
            print(f"{name:27s} {order:11s} eps={eps:.0e} max {max(b):4d} params {n_params(b, d):7d}/{N*N} bonds {b}", flush=True)
