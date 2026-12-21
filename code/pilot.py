"""Feasibility pilot, plaintext only: does pooling 21 real clinical sites help?

usage: python3 -I pilot.py <warfarin_clean.npz> <out.json> [seeds=5]

Arms, all on the SAME model family the paper encrypts (projected polynomial network,
d features + bias, H=4, two one-vs-rest heads: high-vs-rest and low-vs-rest, decided
in that order), so a plaintext result here transfers directly to the CKKS circuit:

  local      each site trains on its own training rows only
  pooled     one model on all sites' training rows (what the HE protocol computes)
  avgloc     average of the 21 locally trained parameter vectors (meta-analysis
             baseline, as in privateQTL: no gradients exchanged, models averaged once)
  logreg     multinomial logistic regression on pooled rows (reference ceiling for a
             linear model, NOT encryptable with this circuit)
  majority   predict the medium class always (the trivial baseline)

Split: within each site, stratified 70/30 train/test per seed, so every arm is scored on
the same per-site held-out rows. Standardisation uses pooled TRAINING means/sds; under HE
those come from one secure-aggregation round of sums and counts, which the paper already
has (it is the same primitive as the DP count release).
"""
import sys, os, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import he_model as E  # init/grads/project/sens/B_CLIP, exactly as the paper encrypts
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression

LR, T, R = 0.2, 100, (0.5, 0.5)
HEADS = ((2, 'high'), (0, 'low'))


def standardise(Xtr, X):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-9] = 1.0
    Z = np.clip((X - mu) / sd, -4, 4)
    Z = np.concatenate([Z, np.ones((len(Z), 1))], 1)
    nr = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z * np.minimum(1, E.B_CLIP / np.maximum(nr, 1e-12))


def train(X, y_pm, seed, T=T):
    W, v = E.init(seed, D=X.shape[1])
    W, v = E.project(W, v, *R)
    for _ in range(T):
        gW, gv = E.grads('poly', W, v, X, y_pm)
        W, v = E.project(W - LR * gW, v - LR * gv, *R)
    return W, v


def score(models, X):
    return [E.fwd('poly', W, v, X) for W, v in models]


def thresholds(s_hi, s_lo, y):
    """pick (a, b) on validation rows: high if s_hi > a, else low if s_lo > b, else medium"""
    best, out = -1, (0.0, 0.0)
    for a in np.quantile(s_hi, np.linspace(0.02, 0.98, 49)):
        for b in np.quantile(s_lo, np.linspace(0.02, 0.98, 49)):
            p = np.where(s_hi > a, 2, np.where(s_lo > b, 0, 1))
            f = f1_score(y, p, average='macro')
            if f > best:
                best, out = f, (float(a), float(b))
    return out, best


def predict(a, b, s_hi, s_lo):
    return np.where(s_hi > a, 2, np.where(s_lo > b, 0, 1))


def main(npz, out_json, nseeds=5):
    D = np.load(npz, allow_pickle=True)
    X0, y, site = D['X'], D['y'], D['site']
    sites = sorted(set(site.tolist()))
    res = {'sites': sites, 'site_sizes': {str(s): int((site == s).sum()) for s in sites},
           'n': int(len(y)), 'seeds': int(nseeds), 'arms': {}}
    per = {k: {str(s): [] for s in sites} for k in ('local', 'pooled', 'avgloc', 'logreg', 'majority')}
    glob = {k: [] for k in per}

    for seed in range(int(nseeds)):
        rng = np.random.default_rng(seed)
        tr = np.zeros(len(y), bool)
        va = np.zeros(len(y), bool)
        for s in sites:                       # stratified 70/15/15 per site (val for thresholds)
            for c in (0, 1, 2):
                idx = np.where((site == s) & (y == c))[0]
                rng.shuffle(idx)
                n1, n2 = int(0.70 * len(idx)), int(0.85 * len(idx))
                tr[idx[:n1]] = True
                va[idx[n1:n2]] = True
        te = ~(tr | va)

        Z = standardise(X0[tr], X0)
        ypm = {c: np.where(y == c, 1.0, -1.0) for c in (0, 2)}

        # pooled
        pooled = [train(Z[tr], ypm[c][tr], seed) for c, _ in HEADS]
        # local (one model per site)
        local = {s: [train(Z[tr & (site == s)], ypm[c][tr & (site == s)], seed) for c, _ in HEADS]
                 for s in sites}
        # averaged local models (meta-analysis baseline), weighted by site training size
        wts = np.array([float((tr & (site == s)).sum()) for s in sites])
        wts /= wts.sum()
        avg = []
        for h in range(len(HEADS)):
            Wa = sum(w * local[s][h][0] for w, s in zip(wts, sites))
            va_ = sum(w * local[s][h][1] for w, s in zip(wts, sites))
            avg.append(E.project(Wa, va_, *R))

        # logistic-regression reference
        lr = LogisticRegression(max_iter=2000, C=1.0)
        lr.fit(Z[tr], y[tr])

        def eval_arm(models, name, mask_tr_for_thr=None):
            sv = score(models, Z[va]); st = score(models, Z[te])
            (a, b), _ = thresholds(sv[0], sv[1], y[va])
            pte = predict(a, b, st[0], st[1])
            glob[name].append(float(f1_score(y[te], pte, average='macro')))
            ste = site[te]
            for s in sites:
                m = ste == s
                if m.sum() >= 5:
                    per[name][str(s)].append(float(f1_score(y[te][m], pte[m], average='macro')))

        eval_arm(pooled, 'pooled')
        eval_arm(avg, 'avgloc')

        # local: each site uses its own model and its own validation rows for thresholds
        pte_local = np.zeros(te.sum(), int)
        ste = site[te]
        for s in sites:
            sv = score(local[s], Z[va & (site == s)])
            (a, b), _ = thresholds(sv[0], sv[1], y[va & (site == s)])
            m = ste == s
            st = score(local[s], Z[te][m])
            pte_local[m] = predict(a, b, st[0], st[1])
            if m.sum() >= 5:
                per['local'][str(s)].append(float(f1_score(y[te][m], pte_local[m], average='macro')))
        glob['local'].append(float(f1_score(y[te], pte_local, average='macro')))

        plr = lr.predict(Z[te])
        glob['logreg'].append(float(f1_score(y[te], plr, average='macro')))
        pmaj = np.ones(te.sum(), int)
        glob['majority'].append(float(f1_score(y[te], pmaj, average='macro')))
        for s in sites:
            m = ste == s
            if m.sum() >= 5:
                per['logreg'][str(s)].append(float(f1_score(y[te][m], plr[m], average='macro')))
                per['majority'][str(s)].append(float(f1_score(y[te][m], pmaj[m], average='macro')))
        print('seed', seed, {k: round(glob[k][-1], 4) for k in glob}, flush=True)

    for k in glob:
        res['arms'][k] = {
            'global_macro_f1_mean': float(np.mean(glob[k])),
            'global_macro_f1_sd': float(np.std(glob[k])),
            'per_seed': glob[k],
            'per_site_mean': {s: (float(np.mean(v)) if v else None) for s, v in per[k].items()},
        }
    # headline: how many sites does pooling beat local training at?
    wins = [s for s in per['pooled']
            if per['pooled'][s] and per['local'][s]
            and np.mean(per['pooled'][s]) > np.mean(per['local'][s])]
    res['pooled_beats_local_at_n_sites'] = len(wins)
    res['pooled_beats_local_sites'] = sorted(wins, key=int)
    res['avgloc_beats_local_at_n_sites'] = len([
        s for s in per['avgloc'] if per['avgloc'][s] and per['local'][s]
        and np.mean(per['avgloc'][s]) > np.mean(per['local'][s])])
    with open(out_json, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'per_site_mean'}
                      for k, v in res['arms'].items()}, indent=1))
    print('pooled beats local at', res['pooled_beats_local_at_n_sites'], 'of', len(sites), 'sites')
    print('avgloc beats local at', res['avgloc_beats_local_at_n_sites'], 'of', len(sites), 'sites')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 5)
