"""Checks of the building blocks of knd_vlasov.py (run on the server): digit maps, shared-prefix corner evaluation,
mode / moment / norm contractions, dense <-> train conversion, unfolding spectra."""
import itertools, math, torch
from qtt import tt_eval
from knd_vlasov import Layout, to_sites, tt_to_dense, tt_interp, tt_modes, tt_moments, tt_norm2, tt_svd_lay, bonds_for, cross_os, round_np, to_gpu
dev = 'cuda'; torch.manual_seed(0); ok = True
for d, L, spec in [(1, 5, 'fused'), (2, 4, 'fused'), (2, 4, 'pairs'), (3, 3, 'fused'), (3, 3, 'pairs'), (3, 3, '012,345'), (2, 5, '0,2,1,3')]:
    D = 2*d; N = 2**L; lay = Layout(spec, d, L, dev); r = 5
    cores = [torch.randn(1 if s == 0 else r, lay.dl, 1 if s == lay.S-1 else r, dtype=torch.float64, device=dev)/math.sqrt(r) for s in range(lay.S)]
    idx = torch.randint(0, N, (5000, D), device=dev); e1 = int((lay.index(lay.digits(idx)) != idx).sum())
    f = tt_to_dense(cores, lay); v_pt = tt_eval(cores, lay.digits(idx)); e2 = float((f[tuple(idx.T)] - v_pt).abs().max()/v_pt.abs().max())
    e3 = float((to_sites(f, lay)[tuple(lay.digits(idx).T)] - v_pt).abs().max()/v_pt.abs().max())
    i0 = torch.randint(0, N, (3000, D), device=dev); i0[:50] = N-1; i0[50:100] = 0; w1 = torch.rand(3000, D, dtype=torch.float64, device=dev); w0 = 1 - w1; w0[:20, d:] = 0
    fast = tt_interp(cores, lay, i0, w0, w1); slow = torch.zeros_like(fast)
    for b in itertools.product([0, 1], repeat=D):
        bt = torch.tensor(b, device=dev); w = torch.where(bt.bool(), w1, w0).prod(1); slow += w*tt_eval(cores, lay.digits(torch.remainder(i0 + bt, N)))
    e4 = float((fast - slow).abs().max()/slow.abs().max())
    ph = torch.rand(7, D, dtype=torch.float64, device=dev); g = torch.stack(torch.meshgrid(*[torch.arange(N, device=dev)]*D, indexing='ij'), -1).reshape(-1, D).double()
    direct = (f.reshape(-1).to(torch.complex128)[None]*torch.exp(-1j*(ph @ g.T))).sum(1); e5 = float((tt_modes(cores, lay, ph) - direct).abs().max()/direct.abs().max())
    a = D-1; S_, T_, Q_ = tt_moments(cores, lay, a); ff = f.reshape(-1); e6 = max(abs(S_ - float(ff.sum())), abs(T_ - float((ff*g[:, a]).sum())), abs(Q_ - float((ff*g[:, a]**2).sum())))/float((ff.abs()*g[:, a]**2).sum())
    e7 = abs(tt_norm2(cores) - float((ff*ff).sum()))/float((ff*ff).sum())
    svs, nrm = tt_svd_lay(to_sites(f, lay), lay, tol=1e-6); bd = [len(s) for s in svs]; want = [min(r, lay.dl**(k+1), lay.dl**(lay.S-1-k)) for k in range(lay.S-1)]
    good = e1 == 0 and max(e2, e3, e4, e5, e6, e7) < 1e-9 and bd == want and abs(nrm - math.sqrt(float((ff*ff).sum()))) < 1e-9*nrm; ok &= good
    print(f'd={d} L={L} layout={spec:8s} roundtrip {e1}  dense {e2:.1e}  sites {e3:.1e}  corners {e4:.1e}  modes {e5:.1e}  moments {e6:.1e}  norm {e7:.1e}  unfolding ranks {bd == want}  {"OK" if good else "FAIL"}')
print('ALL OK' if ok else 'SOMETHING FAILED')
# CPU cross + round against the shared GPU versions on a smooth function
from qtt import tt_cross_os, tt_round
for d, L, spec in [(2, 6, 'fused'), (2, 6, 'pairs'), (3, 5, 'pairs')]:
    D = 2*d; N = 2**L; lay = Layout(spec, d, L, dev)
    def fun(dg):
        x = lay.index(dg).double()/N; return torch.exp(-8*((x - 0.5)**2).sum(1))*(1 + 0.3*torch.cos(2*math.pi*x[:, 0] + 3*x[:, -1]))
    idx = torch.randint(0, N, (20000, D), device=dev); ex = fun(lay.digits(idx)); res = []
    c1, _, n1 = cross_os(fun, lay.S, [24]*(lay.S-1), sweeps=3, dev=dev, d=lay.dl); c1 = to_gpu(round_np(c1, 24, 1e-8))
    c2, _, n2 = tt_cross_os(fun, lay.S, [24]*(lay.S-1), sweeps=3, dev=dev, d=lay.dl); c2 = tt_round(c2, 24, 1e-8)
    e1, e2 = [float(torch.linalg.vector_norm(tt_eval(c, lay.digits(idx)) - ex)/torch.linalg.vector_norm(ex)) for c in (c1, c2)]
    print(f'cross d={d} L={L} {spec}: cpu error {e1:.1e} ({n1} evaluations)  shared error {e2:.1e} ({n2} evaluations)')
# more than 25 binary axes (128^4): dense <-> train conversion by index arithmetic
lay = Layout('pairs', 2, 7, dev); cores = [torch.randn(1 if s == 0 else 3, lay.dl, 1 if s == lay.S-1 else 3, dtype=torch.float32, device=dev) for s in range(lay.S)]
f = tt_to_dense(cores, lay); idx = torch.randint(0, 128, (5000, 4), device=dev); v = tt_eval(cores, lay.digits(idx)); e1 = float((f[tuple(idx.T)] - v).abs().max()/v.abs().max())
ts = to_sites(f, lay); e2 = float((ts.reshape(-1)[sum(lay.digits(idx)[:, k]*lay.dl**(lay.S-1-k) for k in range(lay.S))] - v).abs().max()/v.abs().max()); print(f'128^4 conversion errors {e1:.1e} {e2:.1e}', 'OK' if max(e1, e2) < 1e-4 else 'FAIL')
