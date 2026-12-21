/* Normalised min-sum LDPC decoder (layered schedule) for the Abyss waterfall experiments.
 * Built as a shared library and driven from Python (fec/ldpc.py).
 * The parity-check matrix is given as check-node adjacency lists (CSR). LLR convention: positive
 * means bit 0. Decoding uses the all-zero codeword on a symmetrised channel, so a decoded 1 is a
 * bit error. */
#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline float fsign(float x) { return x < 0 ? -1.f : 1.f; }

/* returns number of iterations used; writes hard decisions to out[] */
int decode(int n, int m, const int *rowptr, const int *cols, const float *llr_in,
           int max_iter, float alpha, unsigned char *out)
{
    int E = rowptr[m];
    float *L = malloc(sizeof(float) * n);       /* posterior LLRs */
    float *R = calloc(E, sizeof(float));         /* check-to-variable messages */
    memcpy(L, llr_in, sizeof(float) * n);
    int it;
    for (it = 1; it <= max_iter; it++) {
        for (int c = 0; c < m; c++) {
            int a = rowptr[c], b = rowptr[c + 1];
            float min1 = 1e30f, min2 = 1e30f, sgn = 1.f; int pos = -1;
            float q[64];
            for (int e = a; e < b; e++) {
                q[e - a] = L[cols[e]] - R[e];
                float v = fabsf(q[e - a]);
                sgn *= fsign(q[e - a]);
                if (v < min1) { min2 = min1; min1 = v; pos = e; }
                else if (v < min2) min2 = v;
            }
            for (int e = a; e < b; e++) {
                float mag = (e == pos ? min2 : min1) * alpha;
                float r = sgn * fsign(q[e - a]) * mag;
                R[e] = r;
                L[cols[e]] = q[e - a] + r;
            }
        }
        /* syndrome check on hard decisions */
        int ok = 1;
        for (int c = 0; c < m && ok; c++) {
            int par = 0;
            for (int e = rowptr[c]; e < rowptr[c + 1]; e++) par ^= (L[cols[e]] < 0);
            if (par) ok = 0;
        }
        if (ok) break;
    }
    for (int i = 0; i < n; i++) out[i] = L[i] < 0;
    free(L); free(R);
    return it > max_iter ? max_iter : it;
}

/* decode many codewords; errors[k] = bit errors in codeword k, iters[k] = iterations */
void decode_many(int ncw, int n, int m, const int *rowptr, const int *cols, const float *llr,
                 int max_iter, float alpha, int *errors, int *iters)
{
    unsigned char *out = malloc(n);
    for (int k = 0; k < ncw; k++) {
        iters[k] = decode(n, m, rowptr, cols, llr + (size_t)k * n, max_iter, alpha, out);
        int e = 0;
        for (int i = 0; i < n; i++) e += out[i];
        errors[k] = e;
    }
    free(out);
}
