"""Quasi-cyclic LDPC code (column weight 3, row weight 15, rate 0.8 = 25% overhead) and a C
normalised min-sum decoder. The circulant shifts are searched so that the Tanner graph has no
4-cycles (girth >= 6)."""
import ctypes, pathlib, subprocess
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if not (HERE / "libldpc.so").exists() or (HERE / "libldpc.so").stat().st_mtime < (HERE / "ldpc.c").stat().st_mtime:
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(HERE / "libldpc.so"), str(HERE / "ldpc.c")], check=True)
_lib = ctypes.CDLL(str(HERE / "libldpc.so"))
_P = np.ctypeslib.ndpointer
_lib.decode_many.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _P(np.int32), _P(np.int32), _P(np.float32),
                             ctypes.c_int, ctypes.c_float, _P(np.int32), _P(np.int32)]


class QCLDPC:
    def __init__(self, Z=1600, J=3, K=15, seed=11):
        rng = np.random.default_rng(seed)
        for _ in range(10000):
            S = rng.integers(0, Z, (J, K))
            S[0] = 0
            if self._girth6(S, Z):
                break
        self.S, self.Z, self.J, self.K = S, Z, J, K
        self.n, self.m = K * Z, J * Z
        rows = []
        for j in range(J):
            for r in range(Z):
                rows.append([k * Z + (r + S[j, k]) % Z for k in range(K)])
        cols = np.array(rows, dtype=np.int32)
        self.rowptr = np.arange(0, cols.size + 1, K, dtype=np.int32)
        self.cols = cols.ravel()
        self.rate = 1 - self.m / self.n          # full-rank assumption; QC with J=3 loses at most a few rows

    @staticmethod
    def _girth6(S, Z):
        J, K = S.shape
        for a in range(J):
            for b in range(a + 1, J):
                for i in range(K):
                    for j in range(i + 1, K):
                        if (S[a, i] - S[a, j] + S[b, j] - S[b, i]) % Z == 0:
                            return False
        return True

    def decode(self, llr, max_iter=50, alpha=0.75):
        """llr: (ncw, n) float. Returns (bit errors per codeword, iterations per codeword)."""
        llr = np.ascontiguousarray(llr, dtype=np.float32)
        ncw = llr.shape[0]
        err = np.zeros(ncw, np.int32)
        its = np.zeros(ncw, np.int32)
        _lib.decode_many(ncw, self.n, self.m, self.rowptr, self.cols, llr.ravel(), max_iter, alpha, err, its)
        return err, its
