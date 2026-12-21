import numpy as np
import torch
from abyss.link import Signal, Link
from abyss.learned import LearnedDBP, CnnBiLstm, PerturbLS
from abyss import dsp


import pytest


@pytest.mark.parametrize("n_spans", [12, 13])          # 13: the last layer gets the one leftover span
def test_untrained_ldbp_equals_lumped_dbp(n_spans):
    sig, link = Signal(n_sym=2 ** 11), Link(n_spans=n_spans)
    rng = np.random.default_rng(0)
    y = (rng.standard_normal((2, 2 ** 12)) + 1j * rng.standard_normal((2, 2 ** 12))) * 0.03
    m = LearnedDBP(link, sig, spans_per_step=4, power_filter=False)
    with torch.no_grad():
        a = m(torch.tensor(y[None]))[0].numpy()
    b = dsp.dbp(y, 2 * sig.baud, link, 1, 1.0, spans_per_step=4)
    assert np.max(np.abs(a - b)) / np.max(np.abs(b)) < 1e-6


def test_nn_shapes_and_complexity():
    m = CnnBiLstm()
    r = torch.randn(3, 2, 256, dtype=torch.complex64)
    assert m(r).shape == r.shape
    assert m.real_mults_per_symbol() > 1000


def test_perturbation_fit_recovers_a_known_nonlinearity():
    rng = np.random.default_rng(1)
    s = (rng.choice([-3, -1, 1, 3], (2, 4000)) + 1j * rng.choice([-3, -1, 1, 3], (2, 4000))) / np.sqrt(10)
    pb = PerturbLS(2)
    true = rng.standard_normal(len(pb.mn)) * 0.01 + 1j * rng.standard_normal(len(pb.mn)) * 0.01
    pb.coef = -true
    r = pb.apply(s)                                # r = s - F(s) true
    fit = PerturbLS(2).fit(r, s)
    assert dsp.snr_db(fit.apply(r), s) > dsp.snr_db(r, s) + 10
