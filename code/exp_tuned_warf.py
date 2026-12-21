"""Two checks asked for by the third review: a tuned tree ceiling, and a target-INR ablation.

usage: python3 -I exp_tuned_warf.py <warfarin_clean.npz> <out.json> [seeds=5]

  hgb_grid      The ceiling claim in the paper rested on gradient-boosted trees at scikit-learn
                defaults, which establishes only that a DEFAULT tree ensemble does not beat the
                encryptable circuit. Here the boosting hyper-parameters are searched on the
                validation rows of each seed (never on test), the best configuration is refitted,
                and the same two-threshold decision rule our model uses is tuned on the same
                validation rows. Reported whichever way it comes out.
  no_target_inr Target INR is kept as a feature in the paper because the published IWPC equations
                are fitted on patients with a recorded target, but it partly encodes the clinical
                indication. This refits the joint and per-site arms without it (and without its
                missingness indicator) on the same splits.

Same per-seed 70/15/15 within-site splits and the same model as exp_clinical_warf.py, so every
number here drops in beside the paper's existing arms.
"""
import sys, os, json, time, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_clinical_warf as C  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from scipy import stats  # noqa: E402

GRID = {
    'learning_rate': [0.03, 0.06, 0.1],
    'max_leaf_nodes': [7, 15, 31],
    'max_depth': [None, 4],
    'min_samples_leaf': [20, 50],
}


def macro(y, p):
    return float(f1_score(y, p, average='macro', labels=[0, 1, 2], zero_division=0))


def two_threshold(pv, pt, yva, yte):
    """The decision rule our model uses: pick both thresholds on validation, score on test."""
    g = np.linspace(0.02, 0.98, 49)
    best, ab = -1.0, (0.5, 0.5)
    for a in np.quantile(pv[:, 2], g):
        hi = pv[:, 2] > a
        for b in np.quantile(pv[:, 0], g):
            q = np.where(hi, 2, np.where(pv[:, 0] > b, 0, 1))
            f = f1_score(yva, q, average='macro', labels=[0, 1, 2], zero_division=0)
            if f > best:
                best, ab = f, (a, b)
    q = np.where(pt[:, 2] > ab[0], 2, np.where(pt[:, 0] > ab[1], 0, 1))
    return macro(yte, q), ab


def paired(a, b):
    x, yv = np.array(a), np.array(b)
    d = x - yv
    t, p = stats.ttest_rel(x, yv)
    ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d)) \
        if len(d) > 1 and d.std() > 0 else (float(d.mean()), float(d.mean()))
    return {'mean_diff': float(d.mean()), 'ci95': [float(ci[0]), float(ci[1])],
            't': float(t), 'p': float(p)}


def main(npz, out_json, nseeds=5):
    t0 = time.time()
    D = np.load(npz, allow_pickle=True)
    X0, y, site = D['X'], D['y'], D['site']
    names = [str(s) for s in D['feat_names']]
    sites = sorted(set(site.tolist()))
    nseeds = int(nseeds)

    inr_cols = [names.index('target_inr'), names.index('target_inr_missing')]
    keep = [j for j in range(X0.shape[1]) if j not in inr_cols]
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]

    got = {k: [] for k in ('hgb_default', 'hgb_grid_argmax', 'hgb_grid_thresholded',
                           'joint', 'joint_no_inr', 'alone', 'alone_no_inr')}
    chosen = []

    # --- _SEED_CACHE: optional resumable per-seed checkpointing (SEED_CACHE_DIR), off by default
    _CD = os.environ.get('SEED_CACHE_DIR')
    _CF = os.path.join(_CD, 'tuned.ckpt.json') if _CD else None
    _start = 0
    if _CF and os.path.exists(_CF):
        _s = json.load(open(_CF))
        _start = _s['done']
        if isinstance(got, dict):
            got.clear(); got.update(_s['got'])
        else:
            got[:] = _s['got']
        if isinstance(chosen, dict):
            chosen.clear(); chosen.update(_s['chosen'])
        else:
            chosen[:] = _s['chosen']
        print('resumed after seed %d' % (_start - 1), flush=True)
    for seed in range(_start, nseeds):
        rng = np.random.default_rng(seed)
        tr = np.zeros(len(y), bool); va = np.zeros(len(y), bool)
        for s in sites:
            for c in (0, 1, 2):
                idx = np.where((site == s) & (y == c))[0]
                rng.shuffle(idx)
                n1, n2 = int(0.70 * len(idx)), int(0.85 * len(idx))
                tr[idx[:n1]] = True; va[idx[n1:n2]] = True
        te = ~(tr | va)
        yte, yva, ste = y[te], y[va], site[te]

        # ---------------- O1: tuned gradient boosting, selected on validation only
        base = HistGradientBoostingClassifier(random_state=seed).fit(X0[tr], y[tr])
        got['hgb_default'].append(macro(yte, base.predict(X0[te])))
        best_f, best_c, best_m = -1.0, None, None
        for cfg in combos:
            m = HistGradientBoostingClassifier(random_state=seed, **cfg).fit(X0[tr], y[tr])
            f = macro(yva, m.predict(X0[va]))
            if f > best_f:
                best_f, best_c, best_m = f, cfg, m
        got['hgb_grid_argmax'].append(macro(yte, best_m.predict(X0[te])))
        ft, ab = two_threshold(best_m.predict_proba(X0[va]), best_m.predict_proba(X0[te]),
                               yva, yte)
        got['hgb_grid_thresholded'].append(ft)
        chosen.append({'seed': seed, 'config': best_c, 'val_macro_f1': best_f,
                       'thresholds': [float(ab[0]), float(ab[1])]})

        # ---------------- O2: target-INR ablation, our own model
        ypm = {c: np.where(y == c, 1.0, -1.0) for c in (0, 2)}
        for tag, cols in (('', list(range(X0.shape[1]))), ('_no_inr', keep)):
            Z = C.standardise(X0[tr][:, cols], X0[:, cols])
            joint = [C.train(Z[tr], ypm[c][tr], seed) for c, _ in C.HEADS]
            got['joint' + tag].append(macro(yte, C.arm_predictions(joint, Z, y, va, te)))
            local = {s: [C.train(Z[tr & (site == s)], ypm[c][tr & (site == s)], seed)
                         for c, _ in C.HEADS] for s in sites}
            p = np.zeros(te.sum(), int)
            for s in sites:
                mva = va & (site == s)
                sv = C.scores(local[s], Z[mva])
                a, b = C.thresholds(sv[0], sv[1], y[mva])
                m = ste == s
                st = C.scores(local[s], Z[te][m])
                p[m] = C.predict(a, b, st[0], st[1])
            got['alone' + tag].append(macro(yte, p))

        print(f'seed {seed} hgb_default={got["hgb_default"][-1]:.3f} '
              f'grid={got["hgb_grid_argmax"][-1]:.3f} '
              f'grid_thr={got["hgb_grid_thresholded"][-1]:.3f} '
              f'joint={got["joint"][-1]:.3f} no_inr={got["joint_no_inr"][-1]:.3f} '
              f'({time.time() - t0:.0f}s)', flush=True)

        if _CF:
            os.makedirs(_CD, exist_ok=True)
            with open(_CF + '.tmp', 'w') as _f:
                json.dump({'done': seed + 1, 'got': got, 'chosen': chosen}, _f, default=float)
            os.replace(_CF + '.tmp', _CF)

    assert all(len(v) == nseeds for v in got.values()), 'seed accumulator length mismatch'
    res = {'seeds': nseeds, 'grid_size': len(combos), 'grid': {k: v for k, v in GRID.items()},
           'arms': {k: {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)),
                        'per_seed': [float(x) for x in v]} for k, v in got.items()},
           'chosen_per_seed': chosen,
           'tests': {
               'joint_vs_hgb_grid_thresholded': paired(got['joint'],
                                                       got['hgb_grid_thresholded']),
               'joint_vs_hgb_grid_argmax': paired(got['joint'], got['hgb_grid_argmax']),
               'joint_vs_joint_no_inr': paired(got['joint'], got['joint_no_inr']),
               'alone_vs_alone_no_inr': paired(got['alone'], got['alone_no_inr'])},
           'runtime_s': time.time() - t0}
    with open(out_json, 'w') as f:
        json.dump(res, f, indent=1)
    print('wrote', out_json, f'{res["runtime_s"]:.0f}s')


if __name__ == '__main__':
    main(*sys.argv[1:])
