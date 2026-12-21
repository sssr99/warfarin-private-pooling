"""Model, DP bound and CKKS helpers shared by every arm: the network the paper encrypts.
"""
import numpy as np
c2 = 0.04; Hh = 4; B_CLIP = 4.0
def init(seed, D=32, H=Hh): g = np.random.default_rng(3 + seed); return 0.3 * g.standard_normal((D, H)), 0.3 * g.standard_normal(H)
def fwd(kind, W, v, X):
    u = X @ W; return ((u + c2 * u * u) if kind == 'poly' else np.maximum(u, 0)) @ v
def grads(kind, W, v, X, y):
    u = X @ W; N = len(y)
    if kind == 'poly': H = u + c2 * u * u; d = 1 + 2 * c2 * u
    else: H = np.maximum(u, 0); d = (u > 0) * 1.0
    e = H @ v - y; return X.T @ ((e[:, None] * v[None, :]) * d) * (2 / N), H.T @ e * (2 / N)
def sens(B, r1, r2, H=Hh):
    um = r1 * B; hm = um + c2 * um ** 2; ym = H * r2 * hm; e = ym + 1
    return e * np.sqrt(H * hm ** 2 + H * (r2 * (1 + 2 * c2 * um) * B) ** 2)
def project(W, v, r1, r2):
    nr = np.linalg.norm(W, axis=0, keepdims=True); W = W * np.minimum(1, r1 / np.maximum(nr, 1e-12)); return W, np.clip(v, -r2, r2)
def ctx_make(levels):
    import tenseal as ts
    c = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=16384, coeff_mod_bit_sizes=[60] + [40] * levels + [60])
    c.global_scale = 2 ** 40; c.generate_galois_keys(); return c
def enc_weights(ctx, W, v, ns):
    import tenseal as ts
    return ([[ts.ckks_vector(ctx, [float(W[j, k])] * ns) for k in range(W.shape[1])] for j in range(W.shape[0])],
            [ts.ckks_vector(ctx, [float(v[k])] * ns) for k in range(len(v))])
