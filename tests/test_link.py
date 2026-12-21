"""The simulator against physics that has a closed form."""
import numpy as np
import scipy.fft as sf
from abyss.link import Signal, Link, Impairments, transmit, propagate, receiver_frontend, theory_ase_snr_db, constellation, log_steps
from abyss import dsp


def test_back_to_back_is_error_free():
    sig = Signal(n_sym=2 ** 12)
    x, fs, S, I = transmit(sig, Impairments.ideal(), np.random.default_rng(0))
    r = dsp.normalise(dsp.matched_filter(receiver_frontend(sf.fft(x, axis=1), fs, sig), 2 * sig.baud, sig), S[0])
    assert dsp.evaluate(r, I[0], sig.mod)["ber"] == 0


def test_launch_power_is_set_per_channel():
    sig = Signal(n_sym=2 ** 12, launch_dbm=3.0)
    x, *_ = transmit(sig, Impairments.ideal(), np.random.default_rng(0))
    p = np.sum(np.mean(np.abs(x) ** 2, axis=1))
    assert abs(10 * np.log10(p / 1e-3) - 3.0) < 1e-6


def test_linear_regime_matches_ase_theory():
    sig = Signal(n_sym=2 ** 13, launch_dbm=-8)
    link = Link(n_spans=40, steps_per_span=8)
    rng = np.random.default_rng(1)
    x, fs, S, I = transmit(sig, Impairments.ideal(), rng)
    X, _ = propagate(x, fs, link, Impairments.ideal(), rng)
    y = receiver_frontend(X, fs, sig)
    r = dsp.normalise(dsp.matched_filter(dsp.cdc(y, 2 * sig.baud, link), 2 * sig.baud, sig), S[0])
    assert abs(dsp.snr_db(r, S[0]) - theory_ase_snr_db(link, sig)) < 0.25


def test_dbp_inverts_noise_free_propagation():
    sig = Signal(n_sym=2 ** 12, launch_dbm=6)
    link = Link(n_spans=20, steps_per_span=24)
    rng = np.random.default_rng(2)
    x, fs, S, I = transmit(sig, Impairments.ideal(), rng)
    X, _ = propagate(x, fs, link, Impairments.ideal(), rng, ase=False)
    y = receiver_frontend(X, fs, sig)
    fs2 = 2 * sig.baud
    snr_cdc = dsp.snr_db(dsp.normalise(dsp.matched_filter(dsp.cdc(y, fs2, link), fs2, sig), S[0]), S[0])
    snr_dbp = dsp.snr_db(dsp.normalise(dsp.matched_filter(dsp.dbp(y, fs2, link, 16), fs2, sig), S[0]), S[0])
    assert snr_dbp > snr_cdc + 10 and snr_dbp > 25


def test_log_steps_cover_the_span_with_equal_nonlinear_phase():
    a = Link().fibre.alpha
    hs = log_steps(a, 60e3, 24)
    z = np.concatenate([[0], np.cumsum(hs)])
    share = np.exp(-a * z[:-1]) - np.exp(-a * z[1:])
    assert abs(z[-1] - 60e3) < 1e-6 and np.allclose(share, share[0])


def test_gray_mapping_neighbours_differ_by_one_bit():
    pts, bps = constellation("16QAM")
    labels = np.arange(16)
    for i in range(16):
        d = np.abs(pts - pts[i])
        nn = np.argsort(d)[1:3]
        for j in nn:
            if abs(d[j] - d[nn[0]]) < 1e-9:
                assert bin(labels[i] ^ labels[j]).count("1") == 1
