"""Shared split, standardisation and evaluation for the warfarin branch.

Institutions are the published IWPC Project Site ids 1-21; nothing is simulated.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import he_model as E  # noqa: E402  (init/grads/project/sens/B_CLIP, as encrypted in the paper)
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402

LR, R = 0.2, (0.5, 0.5)
T_NODP, T_DP = 100, 50
HEADS = ((2, 'high'), (0, 'low'))     # high-vs-rest decided first, then low-vs-rest
LEVELS = 6
NS = 8192                              # CKKS slots at poly_modulus_degree 16384
P_INST = 21                            # real institutions


def load(npz):
    D = np.load(npz, allow_pickle=True)
    return dict(X=D['X'], y=D['y'], site=D['site'], dose=D['dose'],
                feat_names=[str(s) for s in D['feat_names']],
                sites=sorted(set(D['site'].tolist())))


def split(D, seed):
    """Stratified 70/15/15 train/validation/test inside every site."""
    y, site, sites = D['y'], D['site'], D['sites']
    rng = np.random.default_rng(seed)
    tr = np.zeros(len(y), bool); va = np.zeros(len(y), bool)
    for s in sites:
        for c in (0, 1, 2):
            idx = np.where((site == s) & (y == c))[0]
            rng.shuffle(idx)
            n1, n2 = int(0.70 * len(idx)), int(0.85 * len(idx))
            tr[idx[:n1]] = True; va[idx[n1:n2]] = True
    return dict(tr=tr, va=va, te=~(tr | va))


def check(D, S):
    """Assertions that go in the paper: the three parts are disjoint and cover every row,
    every site appears in all three, and no test row is in training."""
    tr, va, te = S['tr'], S['va'], S['te']
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    assert (tr | va | te).all()
    out = {}
    for name, m in (('train', tr), ('val', va), ('test', te)):
        out[name] = int(m.sum())
        assert len(set(D['site'][m].tolist())) == len(D['sites'])
    out['sites'] = len(D['sites'])
    out['class_counts_train'] = [int((D['y'][tr] == c).sum()) for c in (0, 1, 2)]
    return out


def standardise(X, Xtr_ref):
    """Centre/scale with TRAINING statistics, clip, add bias, project rows to ||x|| <= B_CLIP.

    Under HE these means and sds come from one secure-aggregation round of per-site sums and
    counts: the same primitive the paper already uses for the differentially private count release.
    """
    mu, sd = Xtr_ref.mean(0), Xtr_ref.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = np.clip((X - mu) / sd, -4, 4)
    Z = np.concatenate([Z, np.ones((len(Z), 1))], 1)
    nr = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z * np.minimum(1, E.B_CLIP / np.maximum(nr, 1e-12))


def ylab(y, c):
    return np.where(y == c, 1.0, -1.0)


def eps_total(z, T, delta=1e-5, heads=2):
    """zCDP of the gradient releases, converted to (eps, delta). No count release in this
    application: features are each patient's own record, so rho_c = 0."""
    if not z:
        return 0.0
    rho = heads * T / (2.0 * z * z)
    return float(rho + 2 * np.sqrt(rho * np.log(1 / delta)))


def train_plain(X, y, T, seed, z=0.0, rep=0, hist=False):
    W, v = E.init(seed, D=X.shape[1]); W, v = E.project(W, v, *R)
    N = len(y)
    sd = z * 4 * E.sens(E.B_CLIP, *R) / N if z else 0.0
    g = np.random.default_rng(10_000 * (rep + 1) + seed)
    Hst = []
    for _ in range(T):
        gW, gv = E.grads('poly', W, v, X, y)
        if z:
            gW = gW + g.normal(0, sd * np.sqrt(P_INST), gW.shape)
            gv = gv + g.normal(0, sd * np.sqrt(P_INST), gv.shape)
        W, v = E.project(W - LR * gW, v - LR * gv, *R)
        if hist:
            Hst.append((W.copy(), v.copy()))
    return (W, v, Hst) if hist else (W, v)


def train2(X, y, T, seed, z=0.0, rep=0):
    return [train_plain(X, ylab(y, c), T, seed, z, rep + 100 * h) for h, (c, _) in enumerate(HEADS)]


def pred(a, b, s_hi, s_lo):
    return np.where(s_hi > a, 2, np.where(s_lo > b, 0, 1))


def tune(s_hi, s_lo, y, grid_a=np.linspace(0.02, 0.98, 49), grid_b=np.linspace(0.02, 0.98, 49)):
    """One threshold grid for every arm and every table: quantiles 0.02-0.98 in 49 steps, for
    both thresholds, pre-specified. The narrower grid used by earlier versions of this code
    (0.50-0.99 and 0.30-0.95) is reported in the supplement as a sensitivity check only."""
    best = (-1.0, 0.0, 0.0)
    for a in np.quantile(s_hi, grid_a):
        for b in np.quantile(s_lo, grid_b):
            m = f1_score(y, pred(a, b, s_hi, s_lo), average='macro', labels=[0, 1, 2], zero_division=0)
            if m > best[0]:
                best = (m, a, b)
    return best[1], best[2]


def evaluate(models, Xva, yva, Xte, yte, site_te=None):
    """models = [(W, v) high head, (W, v) low head]. Thresholds and the sign check use
    validation rows only."""
    sv, st, flips = [], [], []
    for (W, v), (c, _) in zip(models, HEADS):
        a = E.fwd('poly', W, v, Xva); b = E.fwd('poly', W, v, Xte)
        fl = not np.all(np.isfinite(a)) or np.corrcoef(a, yva == c)[0, 1] < 0
        if fl:
            a, b = -a, -b
        sv.append(np.nan_to_num(a)); st.append(np.nan_to_num(b)); flips.append(bool(fl))
    a, b = tune(sv[0], sv[1], yva)
    p = pred(a, b, st[0], st[1])
    out = dict(macro_f1=float(f1_score(yte, p, average='macro', labels=[0, 1, 2], zero_division=0)),
               high_f1=float(f1_score(yte == 2, p == 2, zero_division=0)),
               low_f1=float(f1_score(yte == 0, p == 0, zero_division=0)),
               high_auroc=float(roc_auc_score(yte == 2, st[0])),
               low_auroc=float(roc_auc_score(yte == 0, st[1])),
               flipped=flips, thresholds=[float(a), float(b)])
    if site_te is not None:
        out['per_site_macro_f1'] = {str(s): float(f1_score(yte[site_te == s], p[site_te == s],
                                                           average='macro', labels=[0, 1, 2], zero_division=0))
                                    for s in sorted(set(site_te.tolist())) if (site_te == s).sum() >= 5}
    out['_pred'] = p
    return out
