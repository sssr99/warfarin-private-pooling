"""Remaining revision items for the warfarin branch (second review, smaller points).

usage: python3 -I exp_extra_warf.py <warfarin_clean.npz> <out.json> [seeds=5]

Produces, on the SAME per-seed 70/15/15 within-site splits and the SAME model as
exp_clinical_warf.py:

  group_counts    cohort and held-out patient counts per self-reported OMB race group and
                  per dose class, so the ancestry table can be read with its denominators.
  genotype_subset joint vs the genotype ablation restricted to the patients whose CYP2C9 and
                  VKORC1 are both observed, so the ablation is not confounded by missingness.
  no_race         joint and alone with the four race indicators removed from the features.
  within20        share of held-out patients whose predicted dose is within 20 percent of the
                  observed dose, for the three-class models (class mapped to the training
                  median dose of that class), the published IWPC algorithms, and a
                  perfect-class oracle that fixes the ceiling the three-class output imposes.
"""
import sys, os, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_clinical_warf as C  # noqa: E402
import he_model as E  # noqa: E402

RACE = ('race_white', 'race_black', 'race_asian', 'race_unknown')


def paired(a, b):
    """Paired t-test over seeds (identical splits, so the pairing is exact)."""
    from scipy import stats
    x, yv = np.array(a), np.array(b)
    d = x - yv
    t, p = stats.ttest_rel(x, yv)
    n = len(d)
    ci = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=stats.sem(d)) \
        if n > 1 and d.std() > 0 else (float(d.mean()), float(d.mean()))
    return {'mean_diff': float(d.mean()), 'ci95': [float(ci[0]), float(ci[1])],
            't': float(t), 'p': float(p),
            'cohens_dz': float(d.mean() / (d.std(ddof=1) + 1e-12))}


def main(npz, out_json, nseeds=5):
    t0 = time.time()
    D = np.load(npz, allow_pickle=True)
    X0, y, site, dose = D['X'], D['y'], D['site'], D['dose']
    names = [str(s) for s in D['feat_names']]
    sites = sorted(set(site.tolist()))
    nseeds = int(nseeds)

    geno_cols = [j for j, n in enumerate(names) if n.startswith(('cyp2c9', 'vkorc1'))]
    clin_cols = [j for j in range(X0.shape[1]) if j not in geno_cols]
    race_cols = [names.index(n) for n in RACE]
    norace_cols = [j for j in range(X0.shape[1]) if j not in race_cols]
    complete = (X0[:, names.index('cyp2c9_missing')] == 0) & \
               (X0[:, names.index('vkorc1_missing')] == 0)

    out = {'seeds': nseeds}

    # ---- cohort-level counts (no split needed)
    out['group_counts'] = {
        'cohort_n': int(len(y)),
        'cohort_by_race': {g: int((X0[:, names.index(g)] == 1).sum()) for g in RACE},
        'cohort_by_class': {str(c): int((y == c).sum()) for c in (0, 1, 2)},
        'genotype_complete_n': int(complete.sum()),
        'genotype_complete_by_class': {str(c): int(((y == c) & complete).sum())
                                       for c in (0, 1, 2)},
    }

    acc = {k: [] for k in ('joint', 'joint_clinical_only', 'alone', 'joint_norace',
                           'alone_norace', 'joint_complete', 'joint_clinical_complete')}
    w20 = {k: [] for k in ('joint', 'alone', 'iwpc_pharmacogenetic', 'iwpc_clinical',
                           'oracle_class', 'joint_logdose_mid')}
    te_counts = {g: [] for g in RACE}
    te_n = []

    # --- _SEED_CACHE: optional resumable per-seed checkpointing (SEED_CACHE_DIR), off by default
    _CD = os.environ.get('SEED_CACHE_DIR')
    _CF = os.path.join(_CD, 'extra.ckpt.json') if _CD else None
    _start = 0
    if _CF and os.path.exists(_CF):
        _s = json.load(open(_CF))
        _start = _s['done']
        if isinstance(acc, dict):
            acc.clear(); acc.update(_s['acc'])
        else:
            acc[:] = _s['acc']
        if isinstance(w20, dict):
            w20.clear(); w20.update(_s['w20'])
        else:
            w20[:] = _s['w20']
        if isinstance(te_counts, dict):
            te_counts.clear(); te_counts.update(_s['te_counts'])
        else:
            te_counts[:] = _s['te_counts']
        if isinstance(te_n, dict):
            te_n.clear(); te_n.update(_s['te_n'])
        else:
            te_n[:] = _s['te_n']
        med = _s['med']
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
        yte, ste, dte = y[te], site[te], dose[te]
        te_n.append(int(te.sum()))
        for g in RACE:
            te_counts[g].append(int((X0[te][:, names.index(g)] == 1).sum()))

        Z = C.standardise(X0[tr], X0)
        Zc = C.standardise(X0[tr][:, clin_cols], X0[:, clin_cols])
        Zn = C.standardise(X0[tr][:, norace_cols], X0[:, norace_cols])
        ypm = {c: np.where(y == c, 1.0, -1.0) for c in (0, 2)}

        # --- joint, clinical-only, race-dropped
        joint = [C.train(Z[tr], ypm[c][tr], seed) for c, _ in C.HEADS]
        p_joint = C.arm_predictions(joint, Z, y, va, te)
        acc['joint'].append(C.macro(yte, p_joint))

        joint_c = [C.train(Zc[tr], ypm[c][tr], seed) for c, _ in C.HEADS]
        p_jc = C.arm_predictions(joint_c, Zc, y, va, te)
        acc['joint_clinical_only'].append(C.macro(yte, p_jc))

        joint_n = [C.train(Zn[tr], ypm[c][tr], seed) for c, _ in C.HEADS]
        p_jn = C.arm_predictions(joint_n, Zn, y, va, te)
        acc['joint_norace'].append(C.macro(yte, p_jn))

        # --- genotype ablation restricted to genotype-complete held-out patients
        mc = complete[te]
        acc['joint_complete'].append(C.macro(yte[mc], p_joint[mc]))
        acc['joint_clinical_complete'].append(C.macro(yte[mc], p_jc[mc]))

        # --- alone, full and race-dropped
        for tag, ZZ in (('alone', Z), ('alone_norace', Zn)):
            local = {s: [C.train(ZZ[tr & (site == s)], ypm[c][tr & (site == s)], seed)
                         for c, _ in C.HEADS] for s in sites}
            p = np.zeros(te.sum(), int)
            for s in sites:
                mva = va & (site == s)
                sv = C.scores(local[s], ZZ[mva])
                a, b = C.thresholds(sv[0], sv[1], y[mva])
                m = ste == s
                st = C.scores(local[s], ZZ[te][m])
                p[m] = C.predict(a, b, st[0], st[1])
            acc[tag].append(C.macro(yte, p))
            if tag == 'alone':
                p_alone = p

        # --- within-20%-of-observed-dose, on the same held-out patients
        med = {c: float(np.median(dose[tr][y[tr] == c])) for c in (0, 1, 2)}
        geo = {c: float(np.exp(np.mean(np.log(dose[tr][y[tr] == c])))) for c in (0, 1, 2)}
        ok = dte > 0

        def share(pred_dose):
            return float((np.abs(pred_dose[ok] - dte[ok]) <= 0.20 * dte[ok]).mean())

        w20['joint'].append(share(np.array([med[c] for c in p_joint])))
        w20['joint_logdose_mid'].append(share(np.array([geo[c] for c in p_joint])))
        w20['alone'].append(share(np.array([med[c] for c in p_alone])))
        w20['oracle_class'].append(share(np.array([med[c] for c in yte])))
        for tag, pg in (('iwpc_pharmacogenetic', True), ('iwpc_clinical', False)):
            w20[tag].append(share(C.iwpc_dose(X0[te], names, pg)))

        print(f'seed {seed} joint={acc["joint"][-1]:.3f} norace={acc["joint_norace"][-1]:.3f} '
              f'complete={acc["joint_complete"][-1]:.3f} w20_joint={w20["joint"][-1]:.3f} '
              f'w20_iwpc={w20["iwpc_pharmacogenetic"][-1]:.3f} '
              f'w20_oracle={w20["oracle_class"][-1]:.3f}', flush=True)

        if _CF:
            os.makedirs(_CD, exist_ok=True)
            with open(_CF + '.tmp', 'w') as _f:
                json.dump({'done': seed + 1, 'acc': acc, 'w20': w20, 'te_counts': te_counts, 'te_n': te_n, 'med': med}, _f, default=float)
            os.replace(_CF + '.tmp', _CF)

    assert all(len(v) == nseeds for v in acc.values()), 'seed accumulator length mismatch'
    assert all(len(v) == nseeds for v in w20.values()), 'seed accumulator length mismatch'
    def agg(d):
        return {k: {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)),
                    'per_seed': [float(x) for x in v]} for k, v in d.items() if v}

    out['class_dose_medians_seed0'] = med
    out['macro_f1'] = agg(acc)
    out['within20'] = agg(w20)
    out['heldout_counts'] = {'mean_n': float(np.mean(te_n)),
                             'by_race_mean': {g: float(np.mean(v)) for g, v in te_counts.items()},
                             'by_race_per_seed': {g: v for g, v in te_counts.items()}}
    out['tests'] = {
        'joint_vs_joint_clinical_complete': paired(acc['joint_complete'],
                                                   acc['joint_clinical_complete']),
        'joint_vs_joint_norace': paired(acc['joint'], acc['joint_norace']),
        'alone_vs_alone_norace': paired(acc['alone'], acc['alone_norace']),
        'joint_w20_vs_iwpc_w20': paired(w20['joint'], w20['iwpc_pharmacogenetic']),
    }
    out['runtime_s'] = time.time() - t0
    with open(out_json, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', out_json, f'{out["runtime_s"]:.0f}s')


if __name__ == '__main__':
    main(*sys.argv[1:])
