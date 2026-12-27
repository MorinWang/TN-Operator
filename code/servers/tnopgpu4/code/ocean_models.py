"""Models for the ocean flow-map forecast. All learned models share the backbone and the inputs
(the last `hist` daily fields of sea level and current, the ocean mask, the mean current, the eddy-energy map, latitude,
and a flag telling which of the two data products the fields come from).
OceanFlowMap : the flow-map operator on a non-periodic masked domain. The network outputs K sea-level-like stage fields h_k (metres).
               psi_k = (g/f) h_k is a stream function; its velocity (-dpsi/dy, dpsi/dx), exactly non-divergent on the sphere,
               is added to today's observed current. Stage k is the effective current of forecast day k. The K stages are
               composed (midpoint sub-steps) into forward or backward flow maps, which are trained against maps of the true currents.
               free=True: the network outputs the 2K velocity components directly (no stream function).
FieldAR      : 'forecast the field, then advect'. The network predicts the next day's (sla, u, v) from the last `hist` days and is
               rolled out autoregressively for 14 days; particles are then integrated through the forecast currents.
FieldDirect  : the same idea without rollout: one pass gives the currents of all 14 days (trained on the fields).
DispNet      : displacement regression. The network outputs the displacement fields of the 3 leads (backward and forward)
               directly, as a correction to the frozen-current displacement (base='frozen') or from nothing (base='none').
No-learning baselines (function baseline_seq): frozen currents, damped persistence towards climatology, climatology."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from common import FNO2d
from ocean_data import H, W, LAT0, DEG, DR, R_EARTH, G, OMEGA, LEADS, TMAX, sample, to_rate, grid, clamp_box, rk4, lat_of

class Block(nn.Module):
    def __init__(s, ci, co):
        super().__init__(); s.a = nn.Conv2d(ci, co, 3, padding=1, padding_mode='replicate'); s.b = nn.Conv2d(co, co, 3, padding=1, padding_mode='replicate')
    def forward(s, x): return F.gelu(s.b(F.gelu(s.a(x))))

class UNet(nn.Module):
    """four resolutions (1, 1/2, 1/4, 1/8), replicate padding at the open boundaries"""
    def __init__(s, cin, cout, w=32, zero_last=False):
        super().__init__(); c = (w, 2*w, 4*w, 4*w)
        s.e = nn.ModuleList([Block(cin, c[0]), Block(c[0], c[1]), Block(c[1], c[2]), Block(c[2], c[3])])
        s.d = nn.ModuleList([Block(c[3]+c[2], c[2]), Block(c[2]+c[1], c[1]), Block(c[1]+c[0], c[0])]); s.out = nn.Conv2d(c[0], cout, 1)
        if zero_last: nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, x):
        sk = []
        for i, e in enumerate(s.e):
            x = e(x if i == 0 else F.avg_pool2d(x, 2)); sk.append(x)
        for i, d in enumerate(s.d):
            x = d(torch.cat([F.interpolate(x, size=sk[2-i].shape[-2:], mode='bilinear', align_corners=False), sk[2-i]], 1))
        return s.out(x)

class PadFNO(nn.Module):
    """the FNO of common.py on the non-periodic box: replicate-pad by 8 cells, apply, crop"""
    def __init__(s, cin, cout, w=32, zero_last=False, modes=16, pad=8):
        super().__init__(); s.pad = pad; s.net = FNO2d(cin, cout, w, modes, 4, zero_last=zero_last)
    def forward(s, x):
        p = s.pad; return s.net(F.pad(x, (p, p, p, p), mode='replicate'))[..., p:-p, p:-p]

def backbone(kind, cin, cout, w, zero_last=True):
    return UNet(cin, cout, w, zero_last) if kind == 'unet' else PadFNO(cin, cout, w, zero_last)

def inputs(ds, x, st):
    """x (B,hist,3,H,W) raw, st (B,6,H,W) -> network input (B,3*hist+6,H,W)"""
    return torch.cat([ds.norm(x).flatten(1, 2), st], 1)

def stage_maps(V, X0, leads=LEADS, nsub=4, fwd_days=None):
    """V (B,K,2,H,W) stage velocities in m/s (stage k = day k..k+1), composed with midpoint sub-steps.
    Returns bwd {lead: X}, fwd {day: X} for points X0 (B,N,2) in index coordinates.
    The velocities are first turned into rates on the grid (spherical metric at the grid latitude) and the rates are interpolated."""
    lat = torch.deg2rad(LAT0 + DEG*torch.arange(H, device=V.device, dtype=V.dtype)).reshape(1, 1, H, 1); c = 86400/(R_EARTH*DR)
    Rn = torch.stack([V[:, :, 0]*(2*c/(W-1))/torch.cos(lat), V[:, :, 1]*(2*c/(H-1))], 2)          # per day, in the [-1,1] coordinates of grid_sample
    Xn = torch.stack([2*X0[..., 0]/(W-1) - 1, 2*X0[..., 1]/(H-1) - 1], -1)[:, :, None]            # (B,N,1,2)
    Rk = Rn.unbind(1)                                                                              # one tensor per stage (cheap backward)
    def samp(k, X): return F.grid_sample(Rk[k], X, mode='bilinear', padding_mode='border', align_corners=True).permute(0, 2, 3, 1)
    def step(k, X, h):
        hh = h/nsub
        for _ in range(nsub): X = (X + hh*samp(k, X + 0.5*hh*samp(k, X))).clamp(-1, 1)
        return X
    def out(X): return torch.stack([(X[..., 0, 0] + 1)*((W-1)/2), (X[..., 0, 1] + 1)*((H-1)/2)], -1)
    bwd = {}; fwd = {}
    for L in leads:
        X = Xn
        for k in range(L-1, -1, -1): X = step(k, X, -1.0)
        bwd[L] = out(X)
    days = set(fwd_days or leads); X = Xn
    for k in range(max(days)):
        X = step(k, X, 1.0)
        if k+1 in days: fwd[k+1] = out(X)
    return bwd, fwd

class OceanFlowMap(nn.Module):
    def __init__(s, cin, K=TMAX, kind='unet', width=32, nsub=4, free=False, hscale=0.1):
        super().__init__(); s.K, s.nsub, s.free, s.hscale = K, nsub, free, hscale
        s.net = backbone(kind, cin, 2*K if free else K, width)
        lat = torch.deg2rad(LAT0 + DEG*torch.arange(H, dtype=torch.float32)).reshape(1, 1, H, 1)
        s.register_buffer('gf', G/(2*OMEGA*torch.sin(lat))); s.register_buffer('cos', torch.cos(lat))
    def increments(s, inp, mask):
        """velocity increments of the K stages (B,K,2,H,W) in m/s and the stage fields h (B,K,H,W) in metres"""
        o = s.net(inp)
        if s.free: return (0.1*o).reshape(o.shape[0], s.K, 2, H, W)*mask[:, None], None
        h = s.hscale*o; psi = s.gf*h
        dpy, dpx = torch.gradient(psi, spacing=DR, dim=(-2, -1))               # d/dlat, d/dlon (per radian)
        return torch.stack([-dpy/R_EARTH, dpx/(R_EARTH*s.cos)], 2)*mask[:, None], h
    def velocities(s, inp, uv0, mask):
        inc, h = s.increments(inp, mask); s.h = h; return uv0[:, None] + inc
    def forward(s, inp, uv0, mask, X0=None, leads=LEADS, fwd_days=None):
        V = s.velocities(inp, uv0, mask); X0 = grid(inp.device, inp.shape[0]) if X0 is None else X0
        return stage_maps(V, X0, leads, s.nsub, fwd_days)

class OceanFlowMapQG(OceanFlowMap):
    """flow map built on the quasi-geostrophic forecast: the QG currents of the 14 days are an input, and the stage velocities are
    the QG currents (mean of the two days of each stage) plus the learned increments; the map form of 'solver plus correction'"""
    def velocities(s, inp, base, mask):
        inc, h = s.increments(inp, mask); s.h = h; return base + inc

class FieldAR(nn.Module):
    def __init__(s, cin, hist=3, kind='unet', width=32):
        super().__init__(); s.hist = hist; s.net = backbone(kind, cin, 3, width)
    def step(s, xh, st):
        """xh (B,hist,3,H,W) normalised -> next normalised field (B,3,H,W)"""
        return xh[:, -1] + s.net(torch.cat([xh.flatten(1, 2), st], 1))*st[:, :1]
    def rollout(s, xh, st, n, ckpt=False):
        out = []
        for _ in range(n):
            y = checkpoint(s.step, xh, st, use_reentrant=False) if ckpt else s.step(xh, st)
            out.append(y); xh = torch.cat([xh[:, 1:], y[:, None]], 1)
        return torch.stack(out, 1)

class FieldDirect(nn.Module):
    """one pass gives the currents of all 14 forecast days (no rollout): the strongest form of 'forecast the field, then advect'"""
    def __init__(s, cin, kind='unet', width=32):
        super().__init__(); s.net = backbone(kind, cin, 2*TMAX, width)
    def forward(s, inp, uvn0, mask):
        """uvn0 (B,2,H,W) today's normalised current -> normalised currents of days 1..14 (B,14,2,H,W)"""
        o = s.net(inp); return uvn0[:, None] + o.reshape(o.shape[0], TMAX, 2, H, W)*mask[:, None]

class QGCorr(nn.Module):
    """the quasi-geostrophic forecast of the 14 days plus a learned correction (the 'solver plus correction' of the 2D study):
    input = the usual input and the normalised QG currents of days 1..14; output = QG currents + correction (normalised)"""
    def __init__(s, cin, kind='unet', width=32):
        super().__init__(); s.net = backbone(kind, cin + 2*TMAX, 2*TMAX, width)
    def forward(s, inp, qgn, mask):
        o = s.net(torch.cat([inp, qgn.flatten(1, 2)], 1)); return qgn + o.reshape(o.shape[0], TMAX, 2, H, W)*mask[:, None]

class DispNet(nn.Module):
    def __init__(s, cin, kind='unet', width=32, base='frozen', nsub=4):
        super().__init__(); s.base, s.nsub = base, nsub; s.net = backbone(kind, cin, 12, width)
        s.register_buffer('sc', torch.tensor([float(L) for L in LEADS]*2).reshape(1, 6, 1, 1)*0.5)     # output unit: half a cell per day of lead
    def forward(s, inp, uv0, mask, X0=None, leads=LEADS, fwd_days=None):
        """displacement fields are defined on the grid; at other points X0 they are interpolated bilinearly"""
        B = inp.shape[0]; o = s.net(inp).reshape(B, 6, 2, H, W)*s.sc[:, :, None]; X0 = grid(inp.device, B) if X0 is None else X0
        if s.base == 'frozen':
            with torch.no_grad(): b0, f0 = stage_maps(uv0[:, None].expand(-1, TMAX, -1, -1, -1), X0, leads, s.nsub)
        else: b0 = {L: X0 for L in leads}; f0 = b0
        bwd = {L: clamp_box(b0[L] + sample(o[:, i], X0)) for i, L in enumerate(leads)}
        fwd = {L: clamp_box(f0[L] + sample(o[:, 3+i], X0)) for i, L in enumerate(leads)}
        return bwd, fwd

def seq_maps(Vseq, X0, leads=LEADS, fwd_days=None):
    """maps of a daily current sequence (B,15,2,H,W) with the integrator of the labels (RK4, linear in time)"""
    bwd = {L: rk4(Vseq, X0, L, 0)[0][0] for L in leads}; days = set(fwd_days or leads)
    return bwd, rk4(Vseq, X0, 0, max(days), record=days)[0]

def ar_seq(net, ds, b, ckpt=False):
    """observed day 0 followed by the 14 forecast days, in m/s"""
    y = net.rollout(ds.norm(b['x']), b['st'], TMAX, ckpt); uv = y[:, :, 1:3]*ds.stats['sd_uv']*b['mask'][:, None]
    return torch.cat([b['x'][:, -1:, 1:3], uv], 1), y

def direct_seq(net, ds, b):
    """observed day 0 followed by the 14 forecast days (m/s), and the normalised forecast"""
    sd = ds.stats['sd_uv']; y = net(inputs(ds, b['x'], b['st']), b['x'][:, -1, 1:3]/sd, b['mask'])
    return torch.cat([b['x'][:, -1:, 1:3], y*sd], 1), y

def qgc_seq(net, ds, b):
    """observed day 0, then QG + correction for days 1..14 (m/s); b['qg'] (B,15,2,H,W) may come from the cache"""
    sd = ds.stats['sd_uv']
    if b.get('qg') is None:
        from ocean_qg import qg_seq
        b['qg'] = qg_seq(b)
    y = net(inputs(ds, b['x'], b['st']), b['qg'][:, 1:].float()/sd, b['mask'])
    return torch.cat([b['x'][:, -1:, 1:3], y*sd], 1), y

def predict(method, net, ds, b, X0=None, fwd_days=None):
    """backward maps {lead: X} and forward maps {day: X} of any method for a batch from Ocean.batch"""
    uv0 = b['x'][:, -1, 1:3]; X0 = grid(uv0.device, uv0.shape[0]) if X0 is None else X0
    if method in ('flowmap', 'disp'): return net(inputs(ds, b['x'], b['st']), uv0, b['mask'], X0, fwd_days=fwd_days)
    if method == 'flowmap_qg':
        if b.get('qg') is None:
            from ocean_qg import qg_seq
            b['qg'] = qg_seq(b)
        qg = b['qg'].float(); inp = torch.cat([inputs(ds, b['x'], b['st']), (qg[:, 1:]/ds.stats['sd_uv']).flatten(1, 2)], 1)
        return net(inp, 0.5*(qg[:, :-1] + qg[:, 1:]), b['mask'], X0, fwd_days=fwd_days)
    if method == 'ar': return seq_maps(ar_seq(net, ds, b)[0], X0, fwd_days=fwd_days)
    if method == 'direct': return seq_maps(direct_seq(net, ds, b)[0], X0, fwd_days=fwd_days)
    if method == 'qgc': return seq_maps(qgc_seq(net, ds, b)[0], X0, fwd_days=fwd_days)
    if method == 'qg':
        from ocean_qg import qg_seq
        return seq_maps(b['qg'] if b.get('qg') is not None else qg_seq(b), X0, fwd_days=fwd_days)
    return seq_maps(baseline_seq(method, uv0, b['clim'], b['rho']), X0, fwd_days=fwd_days)

def baseline_seq(kind, uv0, clim, rho):
    """daily current sequences (B,15,2,H,W) of the no-learning forecasts. uv0, clim (B,2,H,W); rho (B,15) with rho[:,0]=1."""
    T = TMAX + 1
    if kind == 'frozen': return uv0[:, None].expand(-1, T, -1, -1, -1)
    if kind == 'clim': return clim[:, None].expand(-1, T, -1, -1, -1)
    if kind == 'damped': return clim[:, None] + rho[:, :, None, None, None]*(uv0 - clim)[:, None]
    raise ValueError(kind)
