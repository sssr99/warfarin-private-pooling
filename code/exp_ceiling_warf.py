"""Is the encryptable circuit what limits accuracy? An unconstrained model on the same splits.

usage: python3 -I exp_ceiling_warf.py <warfarin_clean.npz> <out.json> [seeds=5]

The paper claims the CKKS circuit is not the binding constraint on accuracy, and supported it
with pooled multinomial logistic regression, which is a weaker model than the two-layer
quadratic network and therefore establishes nothing about the ceiling. This fits gradient-boosted
trees on the same pooled training rows, the same seeds and the same held-out patients, with no
constraint from the encryption at all. Reported whichever way it comes out.
"""
import sys, os, json, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score


def main(npz, out, nseeds=5):
    D = np.load(npz, allow_pickle=True)
    X, y, site = D['X'], D['y'], D['site']
    sites = sorted(set(site.tolist()))
    nseeds = int(nseeds)
    res = {'seeds': nseeds, 'arms': {}}
    got = {'hgb': [], 'rf': [], 'hgb_tuned': []}
    for seed in range(nseeds):
        rng = np.random.default_rng(seed)
        tr = np.zeros(len(y), bool); va = np.zeros(len(y), bool)
        for s in sites:                      # identical split to exp_clinical_warf.py
            for c in (0, 1, 2):
                idx = np.where((site == s) & (y == c))[0]
                rng.shuffle(idx)
                n1, n2 = int(0.70 * len(idx)), int(0.85 * len(idx))
                tr[idx[:n1]] = True; va[idx[n1:n2]] = True
        te = ~(tr | va)
        fit = tr | va                        # arms without threshold tuning fit on both parts
        for name, mdl in (('hgb', HistGradientBoostingClassifier(random_state=seed)),
                          ('rf', RandomForestClassifier(n_estimators=400, random_state=seed,
                                                        n_jobs=4))):
            t0 = time.time()
            mdl.fit(X[fit], y[fit])
            p = mdl.predict(X[te])
            f = float(f1_score(y[te], p, average='macro', labels=[0, 1, 2], zero_division=0))
            got[name].append(f)
            print(f'seed {seed} {name} {f:.4f} ({time.time() - t0:.0f}s)', flush=True)
        # the same decision rule our model gets: fit on training rows only, then pick two
        # probability thresholds on the validation rows, so the comparison is like for like
        m2 = HistGradientBoostingClassifier(random_state=seed).fit(X[tr], y[tr])
        pv, pt = m2.predict_proba(X[va]), m2.predict_proba(X[te])
        best, ab = -1.0, (0.5, 0.5)
        for a in np.quantile(pv[:, 2], np.linspace(0.02, 0.98, 49)):
            for b in np.quantile(pv[:, 0], np.linspace(0.02, 0.98, 49)):
                q = np.where(pv[:, 2] > a, 2, np.where(pv[:, 0] > b, 0, 1))
                f2 = f1_score(y[va], q, average='macro', labels=[0, 1, 2], zero_division=0)
                if f2 > best:
                    best, ab = f2, (a, b)
        q = np.where(pt[:, 2] > ab[0], 2, np.where(pt[:, 0] > ab[1], 0, 1))
        ft = float(f1_score(y[te], q, average='macro', labels=[0, 1, 2], zero_division=0))
        got['hgb_tuned'].append(ft)
        print(f'seed {seed} hgb_tuned {ft:.4f}', flush=True)
    for k, v in got.items():
        res['arms'][k] = {'mean': float(np.mean(v)), 'sd': float(np.std(v)), 'per_seed': v}
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps(res['arms'], indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 5)
