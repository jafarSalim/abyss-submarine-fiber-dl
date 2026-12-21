import numpy as np
from fec.ldpc import QCLDPC


def test_code_has_no_4_cycles_and_right_rate():
    c = QCLDPC()
    assert QCLDPC._girth6(c.S, c.Z)
    assert c.n == 24000 and abs(c.rate - 0.8) < 1e-9


def test_decoder_corrects_a_noisy_all_zero_codeword():
    c = QCLDPC()
    rng = np.random.default_rng(0)
    sigma = 0.55                                   # BPSK AWGN well above the code's threshold
    y = 1 + sigma * rng.standard_normal((4, c.n))
    llr = 2 * y / sigma ** 2
    err, its = c.decode(llr)
    assert np.mean(llr < 0) > 0.02 and err.sum() == 0
