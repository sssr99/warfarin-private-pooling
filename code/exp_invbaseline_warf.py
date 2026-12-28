"""The model-free baseline for the genotype inversion attack.

Fredrikson et al.'s attack is scored in `privacy_attacks_warf.py inv` against the training
marginal: guess the commonest genotype. That baseline answers "what does an attacker who knows
nothing know?", not "what does *releasing the model* cost the patient?", because the inversion
adversary is also handed the patient's non-genetic covariates and the patient's own dose class.
An adversary holding those two things can predict genotype directly, with no access to the model
at all -- VKORC1 -1639 allele frequencies differ strongly by ancestry, and self-reported race is
one of the covariates.

This script fits that model-free predictor on the training split and scores it on exactly the
targets the inversion attack is scored on (the same seeds, the same splits, the same
genotype-known test patients), so the two numbers are directly comparable and the difference is
what the released model adds over an attacker who never sees it.

Four model-free predictors, all fitted only on training rows with the genotype observed:

  marginal      argmax of the training genotype marginal; the baseline the paper quotes today.
  class_only    argmax of P(genotype | observed dose class), from training counts.
  logistic      multinomial logistic regression on non-genetic covariates + the one-hot dose
                class. The natural analogue of the released model's own family.
  trees         histogram gradient boosting on the same inputs. Included so that the baseline
                cannot be dismissed as too weak a learner.

The reported model-free baseline is the strongest of class_only/logistic/trees on the validation
rows -- selected on validation, scored on test, so the selection is not made on the numbers it
reports.

Neither gene's columns, nor their missing indicators, are given to the predictor: the attacker
is assumed to know demographics, comedications and the dose class, not the other gene.

Two model-based attackers are run here as well, so that the comparison is not merely a stronger
baseline against a weak attack:

  inv_flat      the paper's attack, reproduced: global training marginal as the prior, the
                released model as the likelihood of the observed dose class. Checked against
                attacks/inversion.json.
  inv_cond      the same likelihood with the model-free P(genotype | covariates) as the prior,
                i.e. the best attacker that *does* hold the model.

What releasing the model costs a patient is then inv_cond minus model_free: the best adversary
with the model against the best adversary without it, on the same targets.

usage: python3 -I exp_invbaseline_warf.py <out.json> [seeds=5]
"""
import sys, os, json, time
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_warf import load, split, check, standardise, train2, T_NODP
from privacy_attacks_warf import class_loglik, fit_scale
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

NPZ = os.path.join(HERE, '..', 'results', 'warfarin_clean.npz')

VK_COLS = ['vkorc1_1639_GG', 'vkorc1_1639_AG', 'vkorc1_1639_AA']
CYP_COLS = ['cyp2c9_s1s1', 'cyp2c9_s1s2', 'cyp2c9_s1s3', 'cyp2c9_s2s2', 'cyp2c9_s2s3', 'cyp2c9_s3s3']
GENO_COLS = VK_COLS + CYP_COLS + ['vkorc1_missing', 'cyp2c9_missing']


def per_genotype(ghat, gtrue, k, cols):
    """Per-genotype recall and its mean, the same statistics the inversion attack reports."""
    out = {}
    for gi in range(k):
        m = gtrue == gi
        out[cols[gi]] = dict(n=int(m.sum()),
                             recall=(float((ghat[m] == gi).mean()) if m.any() else None))
    rc = [v['recall'] for v in out.values() if v['recall'] is not None]
    return out, (float(np.mean(rc)) if rc else None)


def covariates(X0, keep, y, with_class):
    """Non-genetic covariates, optionally with the patient's own dose class one-hot."""
    A = X0[:, keep]
    if not with_class:
        return A
    oh = np.zeros((len(y), 3))
    oh[np.arange(len(y)), y] = 1.0
    return np.hstack([A, oh])


def run(D, nseed):
    names = [str(n) for n in D['feat_names']]
    keep = [i for i, n in enumerate(names) if n not in GENO_COLS]
    runs = []
    for gene, cols, miss in (('VKORC1_-1639', VK_COLS, 'vkorc1_missing'),
                             ('CYP2C9', CYP_COLS, 'cyp2c9_missing')):
        idx = [names.index(c) for c in cols]
        im = names.index(miss)
        k = len(cols)
        for seed in range(nseed):
            t0 = time.time()
            S = split(D, seed); check(D, S)
            tr, va, te = S['tr'], S['va'], S['te']
            y, X0 = D['y'], D['X']
            obs = X0[:, im] == 0                      # genotype actually recorded
            known_tr, known_va, known_te = tr & obs, va & obs, te & obs
            g = np.argmax(X0[:, idx], 1)
            g_tr, g_va, g_te = g[known_tr], g[known_va], g[known_te]

            # the marginal baseline the paper quotes, recomputed here so the two agree by
            # construction rather than by eye
            prior = np.array([(X0[known_tr][:, j] == 1).mean() for j in idx])
            prior = prior / prior.sum()
            modal = int(np.argmax(prior))
            rec = dict(gene=gene, seed=seed, k=k,
                       n_targets=int(known_te.sum()), n_train=int(known_tr.sum()),
                       prior=[float(p) for p in prior])
            pg, bal = per_genotype(np.full(len(g_te), modal), g_te, k, cols)
            rec['marginal'] = dict(accuracy=float((g_te == modal).mean()),
                                   balanced_accuracy=bal, per_genotype=pg,
                                   val_accuracy=float((g_va == modal).mean()))

            # P(genotype | observed dose class), from training counts
            tab = np.zeros((3, k))
            for c in (0, 1, 2):
                m = y[known_tr] == c
                for gi in range(k):
                    tab[c, gi] = float((g_tr[m] == gi).sum())
            cls_map = np.argmax(tab, 1)
            pred_cls = cls_map[y[known_te]]
            pg, bal = per_genotype(pred_cls, g_te, k, cols)
            rec['class_only'] = dict(accuracy=float((pred_cls == g_te).mean()),
                                     balanced_accuracy=bal, per_genotype=pg,
                                     val_accuracy=float((cls_map[y[known_va]] == g_va).mean()),
                                     map=[int(v) for v in cls_map])

            # covariates (+ dose class) -> genotype, with no access to the released model
            for tag, with_class in (('logistic', True), ('trees', True),
                                    ('logistic_noclass', False)):
                Atr = covariates(X0, keep, y, with_class)[known_tr]
                Ava = covariates(X0, keep, y, with_class)[known_va]
                Ate = covariates(X0, keep, y, with_class)[known_te]
                if tag.startswith('logistic'):
                    mu, sd = Atr.mean(0), Atr.std(0)
                    sd = np.where(sd < 1e-9, 1.0, sd)
                    f = lambda M: np.clip((M - mu) / sd, -4, 4)
                    clf = LogisticRegression(max_iter=2000, alpha=1.0)
                    clf.fit(f(Atr), g_tr)
                    pv, pt = clf.predict(f(Ava)), clf.predict(f(Ate))
                    if not with_class:          # the conditional prior for the model-based attacks
                        lp_cond = np.full((int(known_te.sum()), k), -1e9)
                        lp_cond[:, clf.classes_] = clf.predict_log_proba(f(Ate))
                else:
                    clf = HistGradientBoostingClassifier(random_state=seed)
                    clf.fit(Atr, g_tr)
                    pv, pt = clf.predict(Ava), clf.predict(Ate)
                pg, bal = per_genotype(pt, g_te, k, cols)
                rec[tag] = dict(accuracy=float((pt == g_te).mean()), balanced_accuracy=bal,
                                per_genotype=pg, val_accuracy=float((pv == g_va).mean()))

            # ---- the two model-based attackers, on exactly these targets
            Z = standardise(X0, X0[tr])
            mods = train2(Z[tr], y[tr], T_NODP, seed)
            scale = fit_scale(mods, Z[va], y[va])
            yc = y[known_te]
            ll = np.zeros((len(yc), k))
            for gi, j in enumerate(idx):
                Xg = X0[known_te].copy()
                Xg[:, idx] = 0.0
                Xg[:, j] = 1.0
                ll[:, gi] = class_loglik(mods, standardise(Xg, X0[tr]), yc, scale)
            for tag, lp in (('inv_flat', np.log(np.maximum(prior, 1e-12))[None, :]),
                            ('inv_cond', lp_cond)):
                ghat = np.argmax(ll + lp, 1)
                pg, bal = per_genotype(ghat, g_te, k, cols)
                rec[tag] = dict(accuracy=float((ghat == g_te).mean()),
                                balanced_accuracy=bal, per_genotype=pg, scale=scale)

            # the model-free baseline to quote: the strongest of the three on VALIDATION rows
            fam = ['class_only', 'logistic', 'trees']
            best = max(fam, key=lambda t: rec[t]['val_accuracy'])
            rec['model_free'] = dict(chosen=best, selected_on='validation accuracy',
                                     family=fam, **{k2: rec[best][k2] for k2 in
                                                    ('accuracy', 'balanced_accuracy')})
            rec['runtime_s'] = round(time.time() - t0, 1)
            print(json.dumps(dict(gene=gene, seed=seed, n=rec['n_targets'],
                                  marginal=round(rec['marginal']['accuracy'], 4),
                                  class_only=round(rec['class_only']['accuracy'], 4),
                                  logistic=round(rec['logistic']['accuracy'], 4),
                                  trees=round(rec['trees']['accuracy'], 4),
                                  chosen=best,
                                  model_free=round(rec['model_free']['accuracy'], 4),
                                  inv_flat=round(rec['inv_flat']['accuracy'], 4),
                                  inv_cond=round(rec['inv_cond']['accuracy'], 4))), flush=True)
            runs.append(rec)
    return runs


def tests(runs):
    """Paired over seeds, same splits and the same targets on both sides, so the pairing is
    exact. The comparison that matters is inv_cond vs model_free: the best adversary that holds
    the released model against the best one that does not."""
    out = {}
    for gene in sorted({r['gene'] for r in runs}):
        rs = [r for r in runs if r['gene'] == gene]
        acc = lambda k: np.array([r[k]['accuracy'] for r in rs], float)
        g = {}
        for a, b in (('inv_flat', 'marginal'), ('model_free', 'marginal'),
                     ('inv_cond', 'model_free'), ('inv_flat', 'model_free'),
                     ('inv_cond', 'inv_flat')):
            d = acc(a) - acc(b)
            n = len(d)
            t, p = stats.ttest_rel(acc(a), acc(b))
            ci = (stats.t.interval(0.95, n - 1, loc=d.mean(), scale=stats.sem(d))
                  if n > 1 and d.std() > 0 else (float(d.mean()), float(d.mean())))
            g[f'{a}_vs_{b}'] = {'mean_diff': float(d.mean()),
                                'ci95': [float(ci[0]), float(ci[1])],
                                't': float(t), 'p': float(p)}
        out[gene] = g
    return out


def main():
    out = sys.argv[1]
    nseed = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    D = load(NPZ)
    runs = run(D, nseed)
    json.dump(dict(tests=tests(runs), meta=dict(
        what='model-free baseline for the genotype inversion attack',
        known_to_adversary='non-genetic covariates and the patient own dose class; NOT the model',
        withheld='both genes one-hot columns and their missing indicators',
        selection='strongest of class_only/logistic/trees on validation rows',
        seeds=nseed), runs=runs), open(out, 'w'), indent=1)
    print('wrote', out)


if __name__ == '__main__':
    main()
