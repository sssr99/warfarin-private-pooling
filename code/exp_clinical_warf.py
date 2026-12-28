"""Revision experiments for the warfarin branch (reviewer items R1-3, R2-1/2/3/4, R3-4).

usage: python3 -I exp_clinical_warf.py <warfarin_clean.npz> <out.json> [seeds=5] [seed0=0]

seed0 shifts the seed block: `20 20` runs seeds 20-39, a block never scored before, which is
how the confirmatory run of S2 is produced.

Everything runs in plaintext on the SAME model the paper encrypts (projected polynomial
network, H=4, two one-vs-rest heads) and on the SAME per-seed 70/15/15 within-site splits as
pilot.py, so the numbers drop straight into the paper's tables beside the existing arms.

Arms and measurements produced here:

  fedavg_E<k>   iterative federated averaging: every round each site takes k local full-batch
                gradient steps from the current global weights, the server averages the site
                parameter vectors weighted by training size, and the result is the next global
                model. Communication rounds are matched to the joint arm's T=100 encrypted
                steps (one aggregate release per round), so fedavg_E1 costs the protocol
                exactly as many rounds of communication as encrypted joint training.
  joint/alone/avgloc/logreg/majority   recomputed here under ONE threshold grid (the wide
                0.02-0.98 quantile grid of pilot.py), so every arm in the paper shares a grid.
  ablation      joint and alone with every CYP2C9 and VKORC1 column removed (genotype
                ablation), clinical covariates only.
  perclass      confusion matrix, per-class sensitivity/specificity/precision/F1 and the
                adjacent-vs-opposite error split for the joint model.
  ancestry      macro-F1 of joint and alone within each self-reported OMB race group. The paired
                within-group test is formed from these per-seed values by make_tables_warf.py.
  iwpc          the published IWPC pharmacogenetic and clinical dosing algorithms (NEJM 2009
                360:753, supplementary appendix S1e/S1f), predicted weekly dose binned into
                the same three classes, scored on the same held-out patients.
  tests         paired t-test and bootstrap CI over seeds for joint vs alone and joint vs the
                federated baselines.
"""
import sys, os, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import he_model as E  # noqa: E402
from sklearn.metrics import f1_score, confusion_matrix  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from scipy import stats  # noqa: E402

LR, T, R = 0.2, 100, (0.5, 0.5)
HEADS = ((2, 'high'), (0, 'low'))
GRID = np.linspace(0.02, 0.98, 49)      # the one threshold grid, used for every arm
NARROW_A = np.linspace(0.50, 0.99, 40)  # the other grid, kept as a sensitivity check
NARROW_B = np.linspace(0.30, 0.95, 40)


# ----------------------------------------------------------------- model plumbing
def standardise(Xtr, X):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = np.clip((X - mu) / sd, -4, 4)
    Z = np.concatenate([Z, np.ones((len(Z), 1))], 1)
    nr = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z * np.minimum(1, E.B_CLIP / np.maximum(nr, 1e-12))


def train(X, y_pm, seed, steps=T, W0=None, v0=None):
    if W0 is None:
        W, v = E.init(seed, D=X.shape[1])
        W, v = E.project(W, v, *R)
    else:
        W, v = W0.copy(), v0.copy()
    for _ in range(steps):
        gW, gv = E.grads('poly', W, v, X, y_pm)
        W, v = E.project(W - LR * gW, v - LR * gv, *R)
    return W, v


def thresholds(s_hi, s_lo, y, ga=GRID, gb=GRID):
    best, out = -1.0, (0.0, 0.0)
    qa, qb = np.quantile(s_hi, ga), np.quantile(s_lo, gb)
    for a in qa:
        hi = s_hi > a
        for b in qb:
            p = np.where(hi, 2, np.where(s_lo > b, 0, 1))
            f = f1_score(y, p, average='macro', labels=[0, 1, 2], zero_division=0)
            if f > best:
                best, out = f, (float(a), float(b))
    return out


def predict(a, b, s_hi, s_lo):
    return np.where(s_hi > a, 2, np.where(s_lo > b, 0, 1))


def scores(models, X):
    return [E.fwd('poly', W, v, X) for W, v in models]


def arm_predictions(models, Z, y, va, te, grid=(GRID, GRID)):
    """Tune (a, b) on validation rows, predict on test rows."""
    sv, st = scores(models, Z[va]), scores(models, Z[te])
    a, b = thresholds(sv[0], sv[1], y[va], *grid)
    return predict(a, b, st[0], st[1])


def macro(y, p):
    return float(f1_score(y, p, average='macro', labels=[0, 1, 2], zero_division=0))


# ----------------------------------------------------------------- federated averaging
def fedavg(Z, ypm, tr, site, sites, seed, rounds, local_steps):
    """Iterative FedAvg. One communication round = local_steps local gradient steps at every
    site, then a training-size-weighted average of the site parameter vectors."""
    masks = {s: tr & (site == s) for s in sites}
    wts = np.array([float(masks[s].sum()) for s in sites])
    wts /= wts.sum()
    out = []
    for h, (c, _) in enumerate(HEADS):
        W, v = E.init(seed, D=Z.shape[1])
        W, v = E.project(W, v, *R)
        for _ in range(rounds):
            Ws, vs = [], []
            for s in sites:
                m = masks[s]
                Wl, vl = train(Z[m], ypm[c][m], seed, steps=local_steps, W0=W, v0=v)
                Ws.append(Wl); vs.append(vl)
            W = sum(w * Wi for w, Wi in zip(wts, Ws))
            v = sum(w * vi for w, vi in zip(wts, vs))
            W, v = E.project(W, v, *R)
        out.append((W, v))
    return out


# ----------------------------------------------------------------- IWPC published algorithms
def iwpc_dose(X, names, pharmacogenetic=True):
    """Published IWPC dosing algorithms, NEJM 2009;360:753 supplementary appendix S1e/S1f.
    Returns predicted weekly dose in mg (the algorithms output sqrt(weekly dose))."""
    def c(n):
        return X[:, names.index(n)]
    if pharmacogenetic:
        r = (5.6044
             - 0.2614 * c('age_decade')
             + 0.0087 * c('height_cm')
             + 0.0128 * c('weight_kg')
             - 0.8677 * c('vkorc1_1639_AG')
             - 1.6974 * c('vkorc1_1639_AA')
             - 0.4854 * c('vkorc1_missing')
             - 0.5211 * c('cyp2c9_s1s2')
             - 0.9357 * c('cyp2c9_s1s3')
             - 1.0616 * c('cyp2c9_s2s2')
             - 1.9206 * c('cyp2c9_s2s3')
             - 2.3312 * c('cyp2c9_s3s3')
             - 0.2188 * c('cyp2c9_missing')
             - 0.1092 * c('race_asian')
             - 0.2760 * c('race_black')
             - 0.1032 * c('race_unknown')
             + 1.1816 * c('enzyme_inducer')
             - 0.5503 * c('amiodarone'))
    else:
        r = (4.0376
             - 0.2546 * c('age_decade')
             + 0.0118 * c('height_cm')
             + 0.0134 * c('weight_kg')
             - 0.6752 * c('race_asian')
             + 0.4060 * c('race_black')
             + 0.0443 * c('race_unknown')
             + 1.2799 * c('enzyme_inducer')
             - 0.5695 * c('amiodarone'))
    return np.maximum(r, 0.0) ** 2


def bin_dose(d):
    return np.where(d < 21.0, 0, np.where(d > 49.0, 2, 1))


# ----------------------------------------------------------------- per-class reporting
def perclass(y, p):
    C = confusion_matrix(y, p, labels=[0, 1, 2])
    out = {'confusion': C.tolist()}
    for k in (0, 1, 2):
        tp = C[k, k]; fn = C[k].sum() - tp; fp = C[:, k].sum() - tp
        tn = C.sum() - tp - fn - fp
        out[str(k)] = {
            'n': int(C[k].sum()),
            'sensitivity': float(tp / max(tp + fn, 1)),
            'specificity': float(tn / max(tn + fp, 1)),
            'precision': float(tp / max(tp + fp, 1)),
            'f1': float(f1_score(y == k, p == k, zero_division=0)),
        }
    # how bad are the errors: adjacent (low<->medium, medium<->high) vs opposite (low<->high)
    err = y != p
    opp = ((y == 0) & (p == 2)) | ((y == 2) & (p == 0))
    out['error_rate'] = float(err.mean())
    out['opposite_share_of_all'] = float(opp.mean())
    out['opposite_share_of_errors'] = float(opp.sum() / max(err.sum(), 1))
    return out


def main(npz, out_json, nseeds=5, seed0=0):
    t0 = time.time()
    D = np.load(npz, allow_pickle=True)
    X0, y, site = D['X'], D['y'], D['site']
    names = [str(s) for s in D['feat_names']]
    sites = sorted(set(site.tolist()))
    geno_cols = [j for j, n in enumerate(names) if n.startswith(('cyp2c9', 'vkorc1'))]
    clin_cols = [j for j in range(X0.shape[1]) if j not in geno_cols]
    nseeds = int(nseeds)
    seed0 = int(seed0)

    ARMS = ['majority', 'alone', 'avgloc', 'fedavg_E1', 'fedavg_E5', 'fedavg_E20',
            'joint', 'logreg', 'joint_narrowgrid', 'alone_narrowgrid',
            'joint_clinical_only', 'alone_clinical_only',
            'iwpc_pharmacogenetic', 'iwpc_clinical']
    glob = {k: [] for k in ARMS}
    per_site = {k: {str(s): [] for s in sites} for k in ARMS}
    anc = {k: {} for k in ('joint', 'alone')}
    pcl = []
    conf_rows = []

    # --- _SEED_CACHE: optional resumable per-seed checkpointing (SEED_CACHE_DIR), off by default
    _CD = os.environ.get('SEED_CACHE_DIR')
    _CF = os.path.join(_CD, 'clinical.ckpt.json') if _CD else None
    _start = 0
    if _CF and os.path.exists(_CF):
        _s = json.load(open(_CF))
        _start = _s['done']
        if isinstance(glob, dict):
            glob.clear(); glob.update(_s['glob'])
        else:
            glob[:] = _s['glob']
        if isinstance(per_site, dict):
            per_site.clear(); per_site.update(_s['per_site'])
        else:
            per_site[:] = _s['per_site']
        if isinstance(anc, dict):
            anc.clear(); anc.update(_s['anc'])
        else:
            anc[:] = _s['anc']
        if isinstance(pcl, dict):
            pcl.clear(); pcl.update(_s['pcl'])
        else:
            pcl[:] = _s['pcl']
        if isinstance(conf_rows, dict):
            conf_rows.clear(); conf_rows.update(_s['conf_rows'])
        else:
            conf_rows[:] = _s['conf_rows']
        print('resumed after seed %d' % (_start - 1), flush=True)
    for seed in range(seed0 + _start, seed0 + nseeds):
        rng = np.random.default_rng(seed)
        tr = np.zeros(len(y), bool); va = np.zeros(len(y), bool)
        for s in sites:                      # identical to pilot.py / common_warf.split
            for c in (0, 1, 2):
                idx = np.where((site == s) & (y == c))[0]
                rng.shuffle(idx)
                n1, n2 = int(0.70 * len(idx)), int(0.85 * len(idx))
                tr[idx[:n1]] = True; va[idx[n1:n2]] = True
        te = ~(tr | va)
        yte, ste = y[te], site[te]

        Z = standardise(X0[tr], X0)
        Zc = standardise(X0[tr][:, clin_cols], X0[:, clin_cols])
        ypm = {c: np.where(y == c, 1.0, -1.0) for c in (0, 2)}

        def record(name, p):
            glob[name].append(macro(yte, p))
            for s in sites:
                m = ste == s
                if m.sum() >= 5:
                    per_site[name][str(s)].append(macro(yte[m], p[m]))

        # --- joint (what the protocol computes) and its clinical-only ablation
        joint = [train(Z[tr], ypm[c][tr], seed) for c, _ in HEADS]
        p_joint = arm_predictions(joint, Z, y, va, te)
        record('joint', p_joint)
        record('joint_narrowgrid', arm_predictions(joint, Z, y, va, te, (NARROW_A, NARROW_B)))
        joint_c = [train(Zc[tr], ypm[c][tr], seed) for c, _ in HEADS]
        record('joint_clinical_only', arm_predictions(joint_c, Zc, y, va, te))

        # --- local models, one per site (alone), full and clinical-only
        for tag, ZZ in (('alone', Z), ('alone_clinical_only', Zc)):
            local = {s: [train(ZZ[tr & (site == s)], ypm[c][tr & (site == s)], seed)
                         for c, _ in HEADS] for s in sites}
            p = np.zeros(te.sum(), int)
            pn = np.zeros(te.sum(), int)
            for s in sites:
                mva = va & (site == s)
                sv = scores(local[s], ZZ[mva])
                a, b = thresholds(sv[0], sv[1], y[mva])
                m = ste == s
                st = scores(local[s], ZZ[te][m])
                p[m] = predict(a, b, st[0], st[1])
                if tag == 'alone':
                    an, bn = thresholds(sv[0], sv[1], y[mva], NARROW_A, NARROW_B)
                    pn[m] = predict(an, bn, st[0], st[1])
            record(tag, p)
            if tag == 'alone':
                record('alone_narrowgrid', pn)
                p_alone = p
                localW = local

        # --- one-shot average of the local models (the paper's meta-analysis baseline)
        wts = np.array([float((tr & (site == s)).sum()) for s in sites]); wts /= wts.sum()
        avg = [E.project(sum(w * localW[s][h][0] for w, s in zip(wts, sites)),
                         sum(w * localW[s][h][1] for w, s in zip(wts, sites)), *R)
               for h in range(len(HEADS))]
        record('avgloc', arm_predictions(avg, Z, y, va, te))

        # --- iterative federated averaging, matched communication rounds
        for E_local, rounds in ((1, T), (5, T // 5), (20, T // 20)):
            mdl = fedavg(Z, ypm, tr, site, sites, seed, rounds, E_local)
            record(f'fedavg_E{E_local}', arm_predictions(mdl, Z, y, va, te))

        # --- references
        lr = LogisticRegression(max_iter=2000, C=1.0).fit(Z[tr], y[tr])
        record('logreg', lr.predict(Z[te]))
        record('majority', np.ones(te.sum(), int))

        # --- published IWPC algorithms, binned into the same three classes
        for tag, pg in (('iwpc_pharmacogenetic', True), ('iwpc_clinical', False)):
            record(tag, bin_dose(iwpc_dose(X0[te], names, pg)))

        # --- per-class behaviour of the joint model
        pcl.append(perclass(yte, p_joint))
        conf_rows.append(confusion_matrix(yte, p_joint, labels=[0, 1, 2]).tolist())

        # --- within-ancestry-group performance
        for grp in ('race_white', 'race_black', 'race_asian', 'race_unknown'):
            m = X0[te][:, names.index(grp)] == 1
            if m.sum() >= 20:
                anc['joint'].setdefault(grp, []).append(macro(yte[m], p_joint[m]))
                anc['alone'].setdefault(grp, []).append(macro(yte[m], p_alone[m]))

        print(f'seed {seed} ' + ' '.join(f'{k}={glob[k][-1]:.3f}' for k in ARMS), flush=True)

        if _CF:
            os.makedirs(_CD, exist_ok=True)
            with open(_CF + '.tmp', 'w') as _f:
                json.dump({'done': seed + 1, 'glob': glob, 'per_site': per_site, 'anc': anc, 'pcl': pcl, 'conf_rows': conf_rows}, _f, default=float)
            os.replace(_CF + '.tmp', _CF)

    assert all(len(v) == nseeds for v in glob.values()), 'seed accumulator length mismatch'
    assert len(pcl) == nseeds and len(conf_rows) == nseeds, 'seed accumulator length mismatch'
    # ------------------------------------------------------------- aggregate
    res = {'seeds': nseeds, 'seed0': seed0, 'grid': 'quantiles 0.02-0.98 x 49 (both thresholds)',
           'n_features_full': int(X0.shape[1]) + 1,
           'n_features_clinical_only': len(clin_cols) + 1,
           'genotype_columns_removed': [names[j] for j in geno_cols],
           'arms': {}, 'per_class_joint': pcl, 'confusion_joint': conf_rows,
           'ancestry': {k: {g: {'mean': float(np.mean(v)), 'sd': float(np.std(v)), 'per_seed': v}
                            for g, v in d.items()} for k, d in anc.items()},
           'runtime_s': None}
    for k in ARMS:
        res['arms'][k] = {'mean': float(np.mean(glob[k])), 'sd': float(np.std(glob[k])),
                          'per_seed': glob[k],
                          'per_site_mean': {s: (float(np.mean(v)) if v else None)
                                            for s, v in per_site[k].items()}}

    # paired tests over seeds (same splits, so the pairing is exact)
    def paired(a, b):
        x, yv = np.array(glob[a]), np.array(glob[b])
        d = x - yv
        t, p = stats.ttest_rel(x, yv)
        n = len(d)
        ci = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=stats.sem(d)) if n > 1 and d.std() > 0 else (float(d.mean()), float(d.mean()))
        return {'mean_diff': float(d.mean()), 'ci95': [float(ci[0]), float(ci[1])],
                't': float(t), 'p': float(p), 'cohens_dz': float(d.mean() / (d.std(ddof=1) + 1e-12))}
    res['tests'] = {f'{a}_vs_{b}': paired(a, b) for a, b in
                    (('joint', 'alone'), ('joint', 'avgloc'), ('joint', 'fedavg_E1'),
                     ('joint', 'fedavg_E5'), ('joint', 'fedavg_E20'), ('fedavg_E1', 'avgloc'),
                     ('joint', 'joint_clinical_only'), ('joint', 'iwpc_pharmacogenetic'),
                     ('joint', 'logreg'))}

    res['runtime_s'] = round(time.time() - t0, 1)
    with open(out_json, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: {'mean': round(v['mean'], 4), 'sd': round(v['sd'], 4)}
                      for k, v in res['arms'].items()}, indent=1))
    print(json.dumps(res['tests'], indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 5,
         sys.argv[4] if len(sys.argv) > 4 else 0)
