"""Receiver DSP: chromatic-dispersion compensation, digital backpropagation, matched filtering,
2x2 MIMO equalisation, carrier-phase recovery, and the metrics used throughout (BER, Q, SNR, GMI)."""
import numpy as np
import scipy.fft as sf
from scipy.special import erfcinv
from .link import Fibre, Link, Signal, rrc_spectrum, constellation, log_steps, wiener_phase, FFT_WORKERS

W = FFT_WORKERS


def omega(N, fs):
    return 2 * np.pi * sf.fftfreq(N, 1 / fs)


def cdc(y, fs, link: Link, km=None):
    """Frequency-domain chromatic-dispersion compensation for `km` of fibre (default: the whole link)."""
    L = (km if km is not None else link.length_km) * 1e3
    w = omega(y.shape[1], fs)
    Y = sf.fft(y, axis=1, workers=W)
    return sf.ifft(Y * np.exp(-0.5j * link.fibre.beta2 * w ** 2 * L), axis=1, workers=W)


def dbp(y, fs, link: Link, steps_per_span=1, xi=1.0, n_spans=None, log_step=True, spans_per_step=1):
    """Digital backpropagation (Ip & Kahn): the split-step method run backwards without noise.
    steps_per_span >= 1 steps inside every span (log-spaced), or, with spans_per_step > 1, one
    lumped step for several spans (dispersion of all of them, then the nonlinear phase of all of
    them at once with their effective lengths). xi scales the nonlinear coefficient."""
    fb = link.fibre
    n_spans = n_spans or link.n_spans
    w = omega(y.shape[1], fs)
    L = link.span_km * 1e3
    G = np.exp(fb.alpha * L)
    if spans_per_step > 1:
        leff = (1 - np.exp(-fb.alpha * L)) / fb.alpha
        Y = sf.fft(y, axis=1, workers=W)
        left = n_spans
        while left > 0:
            k = min(spans_per_step, left)
            Y *= np.exp(-0.5j * fb.beta2 * w ** 2 * L * k)
            yt = sf.ifft(Y, axis=1, workers=W)
            p = np.abs(yt[0]) ** 2 + np.abs(yt[1]) ** 2
            yt *= np.exp(-1j * 8 / 9 * fb.gamma * xi * leff * k * p)
            Y = sf.fft(yt, axis=1, workers=W)
            left -= k
        return sf.ifft(Y, axis=1, workers=W)
    hs = log_steps(fb.alpha, L, steps_per_span)[::-1] if log_step else np.full(steps_per_span, L / steps_per_span)
    g8 = 8 / 9 * fb.gamma * xi
    Y = sf.fft(y, axis=1, workers=W) / np.sqrt(G)            # undo the last amplifier
    for _ in range(n_spans):
        # backwards through one span: from its end (low power) to its start (high power)
        for h in hs:
            Y *= np.exp((fb.alpha / 2 - 0.5j * fb.beta2 * w ** 2) * h / 2)
            yt = sf.ifft(Y, axis=1, workers=W)
            p = np.abs(yt[0]) ** 2 + np.abs(yt[1]) ** 2
            yt *= np.exp(-1j * g8 * p * h)
            Y = sf.fft(yt, axis=1, workers=W)
            Y *= np.exp((fb.alpha / 2 - 0.5j * fb.beta2 * w ** 2) * h / 2)
        Y /= np.sqrt(G)                                       # previous amplifier
    Y *= np.sqrt(G)
    return sf.ifft(Y, axis=1, workers=W)


def matched_filter(y, fs, sig: Signal):
    """RRC matched filter and downsampling to one sample per symbol (timing is ideal in simulation)."""
    N = y.shape[1]
    sps = int(round(fs / sig.baud))
    Y = sf.fft(y, axis=1, workers=W) * rrc_spectrum(sf.fftfreq(N, 1 / fs), sig.baud, sig.rolloff)
    return sf.ifft(Y, axis=1, workers=W)[:, ::sps]


def normalise(r, s):
    """Per-polarisation complex gain that best maps r onto s (least squares)."""
    g = np.sum(np.conj(r) * s, axis=1, keepdims=True) / np.sum(np.abs(r) ** 2, axis=1, keepdims=True)
    return r * g


def ls_mimo(r, s, ntaps=15, train=slice(0, 8192)):
    """2x2 MIMO FIR equaliser solved by least squares on known training symbols (data-aided).
    Handles residual PMD, polarisation rotation and the static part of the phase."""
    n = r.shape[1]
    half = ntaps // 2
    # regressor: for each output symbol k, taps r[:, k-half .. k+half] (circular)
    idx = (np.arange(n)[:, None] + np.arange(-half, half + 1)[None, :]) % n
    R = np.concatenate([r[0][idx], r[1][idx]], axis=1)               # (n, 2*ntaps)
    Rt = R[train]
    out = np.empty_like(s)
    for p in range(2):
        wts, *_ = np.linalg.lstsq(Rt, s[p, train], rcond=None)
        out[p] = R @ wts
    return out


def bps_cpr(r, mod, s_known, n_test=32, win=128, pilot_every=64):
    """Blind phase search (Pfau et al.) over a 128-symbol window, with the four-fold ambiguity
    resolved on one pilot per 64 symbols (1.6% overhead). Each pilot is a corner point of the
    constellation, the most reliable phase reference, as transmitted pilots are in practice; here
    the first corner symbol of each block of the known sequence plays that role."""
    pts, _ = constellation(mod)
    amax = np.max(np.abs(pts))
    phis = np.arange(n_test) / n_test * np.pi / 2 - np.pi / 4
    out = np.empty_like(r)
    k = np.ones(win) / win
    N = r.shape[1]
    nb = int(np.ceil(N / pilot_every))
    for p in range(r.shape[0]):
        rot = r[p][None, :] * np.exp(-1j * phis)[:, None]
        d = np.min(np.abs(rot[..., None] - pts[None, None, :]) ** 2, axis=2)
        dsm = np.array([np.convolve(di, k, mode="same") for di in d])
        ph = phis[np.argmin(dsm, axis=0)]
        ph = np.unwrap(ph * 4) / 4
        corner = np.abs(s_known[p]) > amax - 1e-9
        pil = np.array([b * pilot_every + np.argmax(corner[b * pilot_every:(b + 1) * pilot_every]) for b in range(nb)])
        err = np.angle(r[p, pil] * np.exp(-1j * ph[pil]) * np.conj(s_known[p, pil]))
        corr = np.repeat(np.round(err / (np.pi / 2)) * (np.pi / 2), pilot_every)[:N]
        out[p] = r[p] * np.exp(-1j * (ph + corr))
    return out


def rx_impairments(y, fs, sig, rng, lo_linewidth=0.0, rx_snr_db=np.inf, extra_noise_snr_db=np.inf):
    """Receiver-side impairments applied to the stored waveform: LO phase noise, ADC/electrical noise
    (rx_snr_db, in-band) and optional extra in-band noise loading for OSNR sweeps."""
    y = y.copy()
    if lo_linewidth > 0:
        y *= np.exp(1j * wiener_phase(y.shape[1], lo_linewidth, fs, rng))[None, :]
    sps = fs / sig.baud
    p = np.mean(np.abs(y) ** 2, axis=1, keepdims=True)
    for snr in (rx_snr_db, extra_noise_snr_db):
        if np.isfinite(snr):
            var = p / 10 ** (snr / 10) * sps
            y += np.sqrt(var / 2) * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
    return y


# ------------------------------------------------------------------ metrics
def demap_bits(r, mod):
    pts, bps = constellation(mod)
    idx = np.argmin(np.abs(r[..., None] - pts) ** 2, axis=-1)
    return idx


def bits_of(idx, bps):
    return ((idx[..., None] >> np.arange(bps - 1, -1, -1)) & 1).astype(np.uint8)


def ber(r, idx_tx, mod):
    _, bps = constellation(mod)
    b_rx = bits_of(demap_bits(r, mod), bps)
    b_tx = bits_of(idx_tx, bps)
    return float(np.mean(b_rx != b_tx))


def q_db(b):
    b = max(b, 1e-12)
    return float(20 * np.log10(np.sqrt(2) * erfcinv(2 * b)))


def snr_db(r, s):
    return float(10 * np.log10(np.mean(np.abs(s) ** 2) / np.mean(np.abs(r - s) ** 2)))


def llrs(r, mod, noise_var):
    """Max-log bit LLRs (positive means bit 0) for a circular Gaussian channel."""
    pts, bps = constellation(mod)
    lab = bits_of(np.arange(len(pts)), bps)                    # (M, bps)
    d = -np.abs(r[..., None] - pts) ** 2 / noise_var           # (..., M)
    out = np.empty(r.shape + (bps,))
    for b in range(bps):
        m0 = lab[:, b] == 0
        out[..., b] = np.max(d[..., m0], axis=-1) - np.max(d[..., ~m0], axis=-1)
    return out


def gmi(r, idx_tx, mod, noise_var=None):
    """Generalised mutual information in bits per symbol per polarisation (max-log LLRs)."""
    pts, bps = constellation(mod)
    s = pts[idx_tx]
    noise_var = noise_var or np.mean(np.abs(r - s) ** 2)
    L = llrs(r, mod, noise_var)
    b = bits_of(idx_tx, bps)
    sgn = 1 - 2 * b.astype(float)
    return float(bps - np.mean(np.sum(np.logaddexp(0, -sgn * L), axis=-1)) / np.log(2))


def evaluate(r, idx_tx, mod, sl=slice(None)):
    pts, _ = constellation(mod)
    r = r[:, sl]
    idx = idx_tx[:, sl]
    s = pts[idx]
    b = ber(r, idx, mod)
    return {"ber": b, "q_db": q_db(b), "snr_db": snr_db(r, s), "gmi": gmi(r, idx, mod)}
