"""A trans-oceanic submarine link, simulated from the physics up.

Dual-polarisation transmitter (16QAM / 64QAM, root-raised-cosine pulses), a chain of identical
spans of low-loss large-area fibre, each followed by an EDFA that adds amplified spontaneous
emission (ASE), and a coherent receiver front end. Propagation solves the Manakov equation

    dA/dz = -a/2 A - j b2/2 d2A/dt2 + j (8/9) g |A|^2 A

with the symmetric split-step Fourier method on logarithmically spaced steps (each step carries
the same nonlinear phase). Optional impairments for the "realistic" scenario: polarisation-mode
dispersion (one random birefringent section per span), transmitter in-band noise (DAC/driver),
and laser phase noise on the transmitter. Receiver-side impairments (LO phase noise, ADC noise)
are applied in abyss.dsp so that the same stored waveforms can be noise-loaded later.

All quantities are SI (metres, seconds, watts) unless the name says otherwise."""
from dataclasses import dataclass, field, asdict
import numpy as np
import scipy.fft as sf

C = 299_792_458.0
H = 6.62607015e-34
LAMBDA = 1550e-9
F0 = C / LAMBDA
FFT_WORKERS = 2


@dataclass
class Fibre:
    """Pure-silica-core, large-effective-area fibre of the kind used in modern submarine cables."""
    alpha_db_km: float = 0.155       # attenuation
    D_ps_nm_km: float = 20.5         # chromatic dispersion
    gamma_W_km: float = 0.8          # nonlinear coefficient (Aeff ~ 130 um^2)
    pmd_ps_sqrt_km: float = 0.05     # polarisation-mode dispersion coefficient

    @property
    def alpha(self):                 # 1/m (power)
        return self.alpha_db_km / (10 * np.log10(np.e)) / 1e3

    @property
    def beta2(self):                 # s^2/m
        return -self.D_ps_nm_km * 1e-6 * LAMBDA ** 2 / (2 * np.pi * C)

    @property
    def gamma(self):                 # 1/(W m)
        return self.gamma_W_km / 1e3


@dataclass
class Link:
    span_km: float = 60.0
    n_spans: int = 167               # 167 x 60 km = 10,020 km
    nf_db: float = 4.5               # EDFA noise figure
    steps_per_span: int = 24
    fibre: Fibre = field(default_factory=Fibre)

    @property
    def length_km(self):
        return self.span_km * self.n_spans

    @property
    def span_loss_db(self):
        return self.fibre.alpha_db_km * self.span_km


@dataclass
class Signal:
    baud: float = 32e9
    mod: str = "16QAM"
    rolloff: float = 0.1
    n_sym: int = 2 ** 15
    sps_sim: int = 4                 # samples per symbol during propagation
    n_ch: int = 1                    # WDM channels (centre channel is the channel under test)
    spacing: float = 37.5e9
    launch_dbm: float = 2.0          # per channel, both polarisations together


@dataclass
class Impairments:
    pmd: bool = False
    tx_snr_db: float = np.inf        # transmitter in-band SNR (DAC, driver, modulator)
    tx_linewidth: float = 0.0        # Hz, transmitter laser

    @classmethod
    def ideal(cls):
        return cls()

    @classmethod
    def realistic(cls):
        return cls(pmd=True, tx_snr_db=25.0, tx_linewidth=100e3)


# ------------------------------------------------------------------ constellations
def constellation(mod):
    m = {"QPSK": 4, "16QAM": 16, "64QAM": 64}[mod]
    k = int(np.sqrt(m))
    bits_per_axis = int(np.log2(k))
    gray = np.arange(k) ^ (np.arange(k) >> 1)
    levels = 2 * np.arange(k) - (k - 1)
    pts, labels = [], []
    for i in range(k):
        for q in range(k):
            pts.append(levels[i] + 1j * levels[q])
            labels.append((gray[i] << bits_per_axis) | gray[q])
    pts = np.array(pts)
    order = np.argsort(labels)
    pts = pts[order] / np.sqrt(np.mean(np.abs(pts) ** 2))
    return pts.astype(np.complex128), int(np.log2(m))


def rrc_spectrum(f, baud, rolloff):
    """Root-raised-cosine amplitude response (peak 1)."""
    T = 1 / baud
    af = np.abs(f)
    f1 = (1 - rolloff) / (2 * T)
    f2 = (1 + rolloff) / (2 * T)
    H = np.zeros_like(af)
    H[af <= f1] = 1
    mid = (af > f1) & (af <= f2)
    H[mid] = np.sqrt(0.5 * (1 + np.cos(np.pi * T / rolloff * (af[mid] - f1))))
    return H


def wiener_phase(n, linewidth, fs, rng):
    if linewidth <= 0:
        return np.zeros(n)
    return np.cumsum(rng.normal(0, np.sqrt(2 * np.pi * linewidth / fs), n))


# ------------------------------------------------------------------ transmitter
def transmit(sig: Signal, imp: Impairments, rng):
    """Returns the optical field (2, N) in sqrt(W) and the symbols of every channel."""
    pts, bps = constellation(sig.mod)
    fs = sig.baud * sig.sps_sim * (1 if sig.n_ch == 1 else _wdm_factor(sig))
    sps = int(round(fs / sig.baud))
    N = sig.n_sym * sps
    f = sf.fftfreq(N, 1 / fs)
    p_ch = 1e-3 * 10 ** (sig.launch_dbm / 10)
    field_f = np.zeros((2, N), complex)
    syms_all, idx_all = [], []
    offsets = (np.arange(sig.n_ch) - (sig.n_ch - 1) / 2) * sig.spacing
    for ch, df in enumerate(offsets):
        idx = rng.integers(0, len(pts), (2, sig.n_sym))
        s = pts[idx]
        if np.isfinite(imp.tx_snr_db):
            nv = 10 ** (-imp.tx_snr_db / 10)
            s_tx = s + np.sqrt(nv / 2) * (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape))
        else:
            s_tx = s
        # pulse shaping in the frequency domain on the (periodic) symbol sequence
        S = sf.fft(s_tx, axis=1, workers=FFT_WORKERS)
        S = np.tile(S, (1, sps))                              # spectrum of the zero-stuffed sequence
        Hf = rrc_spectrum(f - df, sig.baud, sig.rolloff)
        X = np.roll(S, int(round(df / (fs / N))), axis=1) * Hf
        x = sf.ifft(X, axis=1, workers=FFT_WORKERS)
        if imp.tx_linewidth > 0:
            x *= np.exp(1j * wiener_phase(N, imp.tx_linewidth, fs, rng))
        x *= np.sqrt(p_ch / 2 / np.mean(np.abs(x) ** 2, axis=1, keepdims=True))
        field_f += sf.fft(x, axis=1, workers=FFT_WORKERS)
        syms_all.append(s)
        idx_all.append(idx)
    return sf.ifft(field_f, axis=1, workers=FFT_WORKERS), fs, np.array(syms_all), np.array(idx_all)


def _wdm_factor(sig):
    """Simulation bandwidth for WDM: cover all channels plus nonlinear broadening."""
    span = sig.n_ch * sig.spacing + 2 * sig.baud
    k = 1
    while sig.baud * sig.sps_sim * k < span:
        k *= 2
    return k


# ------------------------------------------------------------------ propagation
def log_steps(alpha, L, K):
    """Step boundaries with equal nonlinear phase per step (equal share of the effective length)."""
    leff = (1 - np.exp(-alpha * L)) / alpha
    k = np.arange(K + 1)
    z = -np.log(1 - k / K * (1 - np.exp(-alpha * L))) / alpha
    z[-1] = L
    return np.diff(z)


def haar_unitary(rng):
    z = (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def propagate(x, fs, link: Link, imp: Impairments, rng, snapshots_km=(), callback=None, ase=True):
    """Split-step propagation through link.n_spans spans. Returns (field at the end, {km: field})."""
    fb = link.fibre
    N = x.shape[1]
    w = 2 * np.pi * sf.fftfreq(N, 1 / fs)
    L = link.span_km * 1e3
    hs = log_steps(fb.alpha, L, link.steps_per_span)
    lin_cache = {}

    def lin(h):
        key = round(h, 6)
        if key not in lin_cache:
            lin_cache[key] = np.exp((-fb.alpha / 2 + 0.5j * fb.beta2 * w ** 2) * h).astype(np.complex64)
        return lin_cache[key]

    G = np.exp(fb.alpha * L)
    nf = 10 ** (link.nf_db / 10)
    nsp = (nf * G - 1) / (2 * (G - 1))
    ase_var = nsp * H * F0 * (G - 1) * fs          # per polarisation, per complex sample
    g8 = 8 / 9 * fb.gamma
    X = sf.fft(x.astype(np.complex64), axis=1, workers=FFT_WORKERS)
    snaps = {}
    want = {int(round(k / link.span_km)): k for k in snapshots_km}
    for s in range(1, link.n_spans + 1):
        # symmetric SSFM with merged linear half steps: D(h1/2) N(h1) D((h1+h2)/2) N(h2) ... D(hK/2)
        X *= lin(hs[0] / 2)
        for i, h in enumerate(hs):
            xt = sf.ifft(X, axis=1, workers=FFT_WORKERS)
            p = np.abs(xt[0]) ** 2 + np.abs(xt[1]) ** 2
            xt *= np.exp(1j * g8 * p * h)
            X = sf.fft(xt, axis=1, workers=FFT_WORKERS)
            X *= lin((h + hs[i + 1]) / 2 if i + 1 < len(hs) else h / 2)
        X *= np.sqrt(G)
        if ase:
            X += sf.fft(np.sqrt(ase_var / 2) * (rng.standard_normal((2, N)) + 1j * rng.standard_normal((2, N))),
                        axis=1, workers=FFT_WORKERS).astype(np.complex64)
        if imp.pmd:
            tau = fb.pmd_ps_sqrt_km * 1e-12 * np.sqrt(link.span_km)
            U = haar_unitary(rng)
            X = (U @ X).astype(np.complex64)
            X[0] *= np.exp(0.5j * w * tau).astype(np.complex64)
            X[1] *= np.exp(-0.5j * w * tau).astype(np.complex64)
        if s in want:
            snaps[want[s]] = X.copy()
        if callback:
            callback(s, X)
    return X, snaps


def receiver_frontend(X, fs, sig: Signal, sps_out=2):
    """Ideal coherent front end: select the centre channel and resample to sps_out (frequency domain)."""
    N = X.shape[1]
    Nout = sig.n_sym * sps_out
    Xc = sf.fftshift(X, axes=1)
    c = N // 2
    sel = Xc[:, c - Nout // 2:c + Nout // 2]
    return sf.ifft(sf.ifftshift(sel, axes=1), axis=1, workers=FFT_WORKERS) * (Nout / N)


def theory_ase_snr_db(link: Link, sig: Signal):
    """Linear (ASE-only) SNR in the signal bandwidth, for checking the simulator."""
    fb = link.fibre
    G = np.exp(fb.alpha * link.span_km * 1e3)
    nf = 10 ** (link.nf_db / 10)
    nsp = (nf * G - 1) / (2 * (G - 1))
    p = 1e-3 * 10 ** (sig.launch_dbm / 10)
    n_ase = 2 * nsp * H * F0 * (G - 1) * sig.baud * link.n_spans   # both polarisations
    return 10 * np.log10(p / n_ase)


def osnr_db(snr_db, baud):
    """OSNR in 0.1 nm (12.5 GHz) from the electrical SNR of a dual-polarisation signal."""
    return snr_db + 10 * np.log10(baud / 12.5e9)


def describe(link, sig, imp):
    return {"link": {**asdict(link), "length_km": link.length_km}, "signal": asdict(sig), "impairments": asdict(imp)}
