"""The deep-learning equalisers.

LearnedDBP  Learned digital backpropagation (after Häger & Pfister): the split-step structure of
            DBP unrolled into a deep network, one layer per step. Each layer is a short complex FIR
            filter (initialised as the least-squares fit of the span's dispersion) followed by a
            Manakov nonlinear phase rotation with a learnable coefficient. All taps and
            coefficients are trained end to end on received data.
CnnBiLstm   A post-equaliser after the linear receiver (after Freire et al.): a 1-D convolution
            over both polarisations, a bidirectional LSTM and a linear read-out that predicts a
            correction to every symbol.
PerturbLS   Perturbation-based nonlinearity compensation (first-order regular perturbation,
            third-order Volterra-like triplets) with coefficients fitted by least squares.

The training helpers align outputs to the transmitted symbols with a per-block 2x2 least-squares
matrix, so learning is not distracted by polarisation rotation or slow phase drift."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .link import Link, Signal, rrc_spectrum, log_steps

torch.set_num_threads(1)
CDTYPE = torch.complex64


def cd_fir(link: Link, sig: Signal, km, ntaps, fs, oob_weight=0.1):
    """Weighted least-squares FIR approximation of -CD over `km` of fibre: exact fit inside the
    signal band, a lightly weighted all-pass target outside it so the filter never amplifies
    out-of-band noise (which would blow up after a hundred cascaded steps)."""
    n = 2048
    f = np.fft.fftfreq(n, 1 / fs)
    w = 2 * np.pi * f
    Hd = np.exp(-0.5j * link.fibre.beta2 * w ** 2 * km * 1e3)
    band = np.abs(f) <= (1 + sig.rolloff) * sig.baud / 2 * 1.05
    wt = np.where(band, 1.0, oob_weight)
    k = np.arange(ntaps) - ntaps // 2
    A = np.exp(-1j * np.outer(w / fs, k)) * wt[:, None]
    h, *_ = np.linalg.lstsq(A, Hd * wt, rcond=None)
    return h


def cconv(x, h):
    """Complex 'same' convolution of x (B, P, N) with taps h (T,) applied to every polarisation."""
    T = h.shape[0]
    xr = torch.view_as_real(x).permute(0, 1, 3, 2).reshape(-1, 2, x.shape[-1])          # (B*P, 2, N)
    hr, hi = h.real.flip(0), h.imag.flip(0)
    wgt = torch.stack([torch.stack([hr, -hi]), torch.stack([hi, hr])])                   # (2 out, 2 in, T)
    y = F.conv1d(F.pad(xr, (T // 2, T // 2)), wgt)
    y = y.reshape(x.shape[0], x.shape[1], 2, -1).permute(0, 1, 3, 2).contiguous()
    return torch.view_as_complex(y)


class LearnedDBP(nn.Module):
    """Learned DBP in the frequency domain. Each of the n_steps layers stands for `spans_per_step`
    spans and has
      - a dispersion filter exp(j(b2 w^2 + b3 w^3 + b4 w^4)) (all-pass, so it can never amplify),
        initialised to the exact inverse dispersion of its spans;
      - a learnable low-pass on the instantaneous power before the nonlinear rotation (the
        'filtered DBP' idea of Du & Lowery, here with a learnable bandwidth per layer);
      - a learnable nonlinear coefficient, initialised to -(8/9) gamma Leff per span.
    With the defaults (no training) it reduces to plain DBP with spans_per_step spans per step."""

    def __init__(self, link: Link, sig: Signal, spans_per_step=1, fs=None, power_filter=True, xi0=1.0):
        super().__init__()
        fs = fs or 2 * sig.baud
        self.fs = fs
        self.spans_per_step = spans_per_step
        self.n_steps = int(np.ceil(link.n_spans / spans_per_step))
        fb = link.fibre
        # spans per layer: the last layer takes the remainder (167 spans = 41 x 4 + 3)
        per = np.full(self.n_steps, spans_per_step, float)
        per[-1] = link.n_spans - spans_per_step * (self.n_steps - 1)
        leff = (1 - np.exp(-fb.alpha * link.span_km * 1e3)) / fb.alpha
        self.wn = 2 * np.pi * fs / 2                                     # normalising frequency
        b2 = -0.5 * fb.beta2 * link.span_km * 1e3 * per * self.wn ** 2   # phase at the band edge, rad
        self.b = nn.Parameter(torch.tensor(np.stack([b2, 0 * b2, 0 * b2], 1), dtype=torch.float64))
        self.register_buffer("gam0", torch.tensor(-8 / 9 * fb.gamma * leff * per, dtype=torch.float64))
        self.lg = nn.Parameter(torch.full((self.n_steps,), float(np.log(xi0)), dtype=torch.float64))   # gamma = gam0 * exp(lg)
        # power low-pass bandwidth as a fraction of fs/2 (log-parameterised); starts wide open
        self.lbw = nn.Parameter(torch.full((self.n_steps,), np.log(4.0), dtype=torch.float64)) if power_filter else None

    def forward(self, x):                      # x: (B, 2, N) complex
        N = x.shape[-1]
        w = torch.fft.fftfreq(N, d=1.0, dtype=torch.float64) * 2              # in units of fs/2, in [-1, 1)
        for k in range(self.n_steps):
            ph = self.b[k, 0] * w ** 2 + self.b[k, 1] * w ** 3 + self.b[k, 2] * w ** 4
            X = torch.fft.fft(x, dim=-1) * torch.exp(1j * ph).to(x.dtype)
            x = torch.fft.ifft(X, dim=-1)
            p = (x.real ** 2 + x.imag ** 2).sum(1, keepdim=True)
            if self.lbw is not None:
                bw = torch.exp(self.lbw[k])
                p = torch.fft.ifft(torch.fft.fft(p, dim=-1) * torch.exp(-(w / bw) ** 2).to(x.dtype), dim=-1).real
            x = x * torch.exp(1j * (self.gam0[k] * torch.exp(self.lg[k]) * p).to(x.real.dtype))
        return x

    def real_mults_per_symbol(self, fft_size=4096, sps=2):
        """Per polarisation and symbol, counted like frequency-domain DBP: per step an overlap-save
        FFT/IFFT pair (50% overlap) and a filter multiply per sample, plus the nonlinear rotation;
        the power low-pass adds one real FFT pair (counted as half a complex one) per step."""
        fft = 2 * 4 * (fft_size / 2) * np.log2(fft_size) / (fft_size / 2)   # FFT+IFFT per new sample
        lin = fft + 4
        nl = (4 + 1 + 4 + 8) / 2
        pf = (fft / 2 + 2) / 2 if self.lbw is not None else 0
        return self.n_steps * sps * (lin + nl + pf)


def to_real(x):
    """(..., 2, N) complex -> (..., 4, N) real."""
    x = torch.as_tensor(x)
    return torch.cat([x[..., 0:1, :].real, x[..., 0:1, :].imag, x[..., 1:2, :].real, x[..., 1:2, :].imag], -2).float()


def to_complex(z):
    return torch.complex(z[..., 0::2, :], z[..., 1::2, :])


class CnnBiLstm(nn.Module):
    def __init__(self, ch=32, hidden=48, k=9):
        super().__init__()
        self.conv = nn.Conv1d(4, ch, k, padding=k // 2)
        self.lstm = nn.LSTM(ch, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, 4)
        self.k, self.ch, self.hidden = k, ch, hidden

    def forward(self, r):                      # r: (B, 2, N) complex symbols -> corrected symbols
        z = torch.cat([r.real, r.imag], 1)                       # (B, 4, N)
        h = torch.tanh(self.conv(z)).transpose(1, 2)             # (B, N, ch)
        h, _ = self.lstm(h)
        d = self.out(h).transpose(1, 2)                          # (B, 4, N)
        return r + torch.complex(d[:, :2], d[:, 2:])

    def real_mults_per_symbol(self):
        """Per dual-polarisation symbol, divided by two for a per-polarisation figure."""
        conv = 4 * self.ch * self.k
        lstm = 2 * 4 * self.hidden * (self.ch + self.hidden)    # two directions, four gates
        lin = 2 * self.hidden * 4
        return (conv + lstm + lin) / 2


class PerturbLS:
    """Delta_x[k] = sum_{m,n} C_mn (x[k+m] x[k+n] x*[k+m+n] + y[k+m] x[k+n] y*[k+m+n]); symmetric for y."""

    def __init__(self, M=6):
        self.M = M
        r = np.arange(-M, M + 1)
        mm, nn_ = np.meshgrid(r, r, indexing="ij")
        keep = np.abs(mm + nn_) <= M
        self.mn = np.stack([mm[keep], nn_[keep]], 1)
        self.coef = None

    def features(self, r, pol):
        x, y = (r[0], r[1]) if pol == 0 else (r[1], r[0])
        n = len(x)
        F_ = np.empty((n, len(self.mn)), complex)
        k = np.arange(n)
        for j, (m, nn_) in enumerate(self.mn):
            F_[:, j] = x[(k + m) % n] * x[(k + nn_) % n] * np.conj(x[(k + m + nn_) % n]) + \
                       y[(k + m) % n] * x[(k + nn_) % n] * np.conj(y[(k + m + nn_) % n])
        return F_

    def fit(self, r, s, ridge=1e-3):
        A = np.concatenate([self.features(r, 0), self.features(r, 1)])
        b = np.concatenate([s[0] - r[0], s[1] - r[1]])
        AhA = A.conj().T @ A
        self.coef = np.linalg.solve(AhA + ridge * np.trace(AhA).real / len(AhA) * np.eye(len(AhA)), A.conj().T @ b)
        return self

    def apply(self, r):
        return np.stack([r[p] + self.features(r, p) @ self.coef for p in range(2)])

    def real_mults_per_symbol(self):
        return len(self.mn) * (2 * 8 + 4)      # two triplet products (2 complex mults each) + coefficient


# ------------------------------------------------------------------ training helpers
def block_align(out, s, block=128):
    """Least-squares 2x2 complex matrix per block mapping out -> s (differentiable). out, s: (B, 2, N)."""
    B, P, N = out.shape
    nb = N // block
    o = out[..., : nb * block].reshape(B, P, nb, block).permute(0, 2, 3, 1)       # (B, nb, block, 2)
    t = s[..., : nb * block].reshape(B, P, nb, block).permute(0, 2, 3, 1)
    oh = o.conj().transpose(-1, -2)
    G = oh @ o + 1e-6 * torch.eye(2, dtype=o.dtype)
    Wm = torch.linalg.solve(G, oh @ t)                                          # (B, nb, 2, 2)
    a = (o @ Wm).permute(0, 3, 1, 2).reshape(B, P, nb * block)
    return a, s[..., : nb * block]
