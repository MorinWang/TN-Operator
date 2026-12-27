"""Linear theory for the tests of knd_vlasov.py: roots of the electrostatic dispersion relation for unit thermal speed,
  D(omega, k) = 1 + (1/|k|^2) * mean over beams of [1 + zeta Z(zeta)],   zeta = (omega/|k| - u_beam)/sqrt(2),
with Z the plasma dispersion function. numpy only (Faddeeva function by Weideman's rational approximation)."""
import json, sys, numpy as np
np.seterr(all='ignore')

_N = 48; _M = 2*_N; _L = np.sqrt(_N/np.sqrt(2)); _t = _L*np.tan(np.arange(-_M+1, _M)*np.pi/_M/2)
_A = np.flipud((np.real(np.fft.fft(np.fft.fftshift(np.concatenate([[0], np.exp(-_t**2)*(_L**2 + _t**2)]))))/(2*_M))[1:_N+1])
def wofz(z):
    z = np.atleast_1d(np.asarray(z, complex)); neg = z.imag < 0; zz = np.where(neg, -z, z)
    w = 2*np.polyval(_A, (_L + 1j*zz)/(_L - 1j*zz))/(_L - 1j*zz)**2 + (1/np.sqrt(np.pi))/(_L - 1j*zz)
    return np.where(neg, 2*np.exp(-z**2) - w, w)

def Zf(z): return 1j*np.sqrt(np.pi)*wofz(z)

def disp(om, kabs, beams):
    return 1 + np.mean([1 + ((om/kabs - u)/np.sqrt(2))*Zf((om/kabs - u)/np.sqrt(2)) for u in beams], 0)/kabs**2

def root(om0, kabs, beams, it=60):
    om = complex(om0)
    for _ in range(it):
        h = 1e-6*(1 + abs(om)); f0 = disp(om, kabs, beams)[0]; d = (disp(om + h, kabs, beams)[0] - disp(om - h, kabs, beams)[0])/(2*h); step = f0/d
        om = om - step
        if not np.isfinite(om) or abs(om) > 20: return complex(np.nan), np.inf
        if abs(step) < 1e-13: break
    return om, abs(disp(om, kabs, beams)[0])

def least_damped(kabs, beams):
    """root with the largest imaginary part, searched from a grid of starting points"""
    best = None
    for re in np.linspace(0, 3, 16):
        for im in np.linspace(-0.6, 0.6, 13):
            try: om, res = root(re + 1j*im, kabs, beams)
            except Exception: continue
            if res < 1e-9 and np.isfinite(om) and abs(om) < 10 and om.real > -1e-9 and (best is None or om.imag > best.imag + 1e-9): best = om
    return best

if __name__ == '__main__':
    out = {}
    for k in (0.3, 0.4, 0.5):
        om = least_damped(k, [0.0]); out[f'landau_k{k}'] = dict(k=k, omega=om.real, gamma=om.imag)
    v0 = 2.4; k0 = 0.2
    for m in ([1, 0, 0], [2, 0, 0], [3, 0, 0], [0, 1, 0], [1, 1, 0], [1, 1, 1], [2, 1, 0], [1, -1, 0]):
        kv = k0*np.array(m, float); kabs = float(np.linalg.norm(kv)); u = v0*kv[0]/kabs; om = least_damped(kabs, [u, -u])
        out['twostream_m' + ''.join(str(i) for i in m)] = dict(mode=m, kabs=kabs, u_beam=u, omega=om.real, gamma=om.imag)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else '/root/tnop/results/knd/theory.json', 'w'), indent=1)
    for k_, v_ in out.items(): print(k_, {a: (round(b, 6) if isinstance(b, float) else b) for a, b in v_.items()})
