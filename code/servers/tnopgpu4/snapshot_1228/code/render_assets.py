"""Small arrays for the figures (run on the server; output is a few MB)."""
import json, os, math, numpy as np, torch
from common import *
from models import FlowMapNO
from transport import backtrace
from qtt import tt_svd, tt_bonds, tt_params
dev = 'cuda'; R = '/root/tnop/results'; D = '/root/tnop/data/decay/N256_test'; out = {}; dt = 0.5; nu = 5e-4
W = torch.tensor(np.load(f'{D}/w_02000.npy')[::2]).to(dev)
out['w256'] = W[8].cpu().numpy().astype(np.float32); out['w64'] = resample(W[8:9], 64)[0].cpu().numpy().astype(np.float32)
cfg = json.load(open(f'{R}/lag_Nc64_K4.json'))['args']
net = FlowMapNO(dt, cfg['Nc'], cfg['K'], cfg['width'] or 32, cfg['modes'] or 16).to(dev).eval(); net.load_state_dict(torch.load(f'{R}/lag_Nc64_K4.pt'))
with torch.no_grad():
    V = net.velocities(W[8:9], torch.full((1,), nu, device=dev))[0]
    s = torch.linspace(0, 2*math.pi, 257, device=dev, dtype=torch.float64); c = torch.linspace(0, 2*math.pi, 25, device=dev, dtype=torch.float64)
    H = torch.stack([s[None, :].expand(25, -1), c[:, None].expand(-1, 257)], -1).reshape(-1, 2); Vv = torch.stack([c[:, None].expand(-1, 257), s[None, :].expand(25, -1)], -1).reshape(-1, 2)
    out['lines_h'] = backtrace(V, H, dt).reshape(25, 257, 2).cpu().numpy().astype(np.float32); out['lines_v'] = backtrace(V, Vv, dt).reshape(25, 257, 2).cpu().numpy().astype(np.float32)
def full(tag, s):
    f = f'{R}/mix/{tag}_s{s}_full.npy'; return torch.tensor(np.load(f).astype(np.float32)).to(dev) if os.path.exists(f) else None
ref = full('lag_dense_N4096', 16); N = 4096
tv = ((torch.roll(ref, -1, 0)-ref).abs() + (torch.roll(ref, -1, 1)-ref).abs())
blk = tv.reshape(16, 256, 16, 256).sum((1, 3)); i, j = np.unravel_index(int(blk[:15, :15].argmax()), (16, 16)); x0, y0 = i*256, j*256       # busiest 512-cell window
sub = tv[x0:x0+512, y0:y0+512].reshape(8, 64, 8, 64).sum((1, 3)); a, b = np.unravel_index(int(sub.argmax()), (8, 8)); x1, y1 = x0+a*64, y0+b*64
out['win'] = np.array([x0, y0, x1, y1])
for tag in ('dns_dense_N4096', 'lag_dense_N4096', 'lag0_dense_N4096', 'lag_qtt_N4096_c128'):
    for s in (0, 8, 16):
        f = full(tag, s)
        if f is None: continue
        out[f'{tag}_s{s}_lo'] = resample(f[None], 768)[0].cpu().numpy().astype(np.float16)
        out[f'{tag}_s{s}_z512'] = f[x0:x0+512, y0:y0+512].cpu().numpy().astype(np.float16); out[f'{tag}_s{s}_z64'] = f[x1:x1+64, y1:y1+64].cpu().numpy().astype(np.float16)
for s in (0, 8, 16):
    f = full('dns_dense_N4096', s); c, _ = tt_svd(f - f.mean(), eps=0.03); out[f'bonds_s{s}'] = np.array(tt_bonds(c))
np.savez_compressed(f'{R}/fig_assets.npz', **out); print({k: v.shape for k, v in out.items()})
