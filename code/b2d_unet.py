"""Modern U-Net with circular padding, the convolutional grid baseline of the b2d work stream.
Pre-activation residual blocks (GroupNorm, GELU, two 3x3 convolutions), as in the U-Nets of diffusion models and of
PDEArena, without attention and without time embedding. All convolutions are periodic."""
import torch, torch.nn as nn, torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(s, cin, cout, groups=8):
        super().__init__(); s.n1 = nn.GroupNorm(groups, cin); s.c1 = nn.Conv2d(cin, cout, 3, padding=1, padding_mode='circular')
        s.n2 = nn.GroupNorm(groups, cout); s.c2 = nn.Conv2d(cout, cout, 3, padding=1, padding_mode='circular')
        s.sk = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(s, x):
        h = s.c1(F.gelu(s.n1(x))); return s.c2(F.gelu(s.n2(h))) + s.sk(x)

class UNetOp(nn.Module):
    """Modern U-Net for periodic fields: 5 levels (16 to 192 channels), 2 residual blocks per level going down and 3 going
    up, stride-2 convolutions down, nearest upsampling + convolution up, skip connections by concatenation; predicts the
    vorticity increment. 9.0 M parameters with the defaults. The grid size must be a multiple of 16."""
    def __init__(s, base=16, mults=(1, 2, 4, 8, 12), nblk=2):
        super().__init__(); ch = [base*m for m in mults]; s.nblk = nblk; cv = lambda a, b, st=1: nn.Conv2d(a, b, 3, stride=st, padding=1, padding_mode='circular')
        s.inp = cv(1, base); s.down = nn.ModuleList(); s.ds = nn.ModuleList(); skip = [base]; c = base
        for i, co in enumerate(ch):
            for _ in range(nblk): s.down.append(ResBlock(c, co)); c = co; skip.append(c)
            if i < len(ch)-1: s.ds.append(cv(c, c, 2)); skip.append(c)
        s.mid = nn.ModuleList([ResBlock(c, c), ResBlock(c, c)]); s.up = nn.ModuleList(); s.us = nn.ModuleList()
        for i, co in reversed(list(enumerate(ch))):
            for _ in range(nblk+1): s.up.append(ResBlock(c + skip.pop(), co)); c = co
            if i > 0: s.us.append(cv(c, c))
        s.on = nn.GroupNorm(8, c); s.out = cv(c, 1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias); s.nlev = len(ch)
    def forward(s, w, nu=None):
        x = s.inp(w[:, None]); hs = [x]; k = 0
        for i in range(s.nlev):
            for _ in range(s.nblk): x = s.down[k](x); k += 1; hs.append(x)
            if i < s.nlev-1: x = s.ds[i](x); hs.append(x)
        for m in s.mid: x = m(x)
        k = 0
        for j in range(s.nlev):
            for _ in range(s.nblk+1): x = s.up[k](torch.cat([x, hs.pop()], 1)); k += 1
            if j < s.nlev-1: x = s.us[j](F.interpolate(x, scale_factor=2, mode='nearest'))
        return w + s.out(F.gelu(s.on(x)))[:, 0]
