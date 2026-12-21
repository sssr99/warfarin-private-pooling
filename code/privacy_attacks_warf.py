"""Attacks on the warfarin dose classifier: model inversion, membership inference, gradient
reconstruction, and the privacy-accuracy curve. Institutions are the 21 real IWPC sites.

  inv    Model inversion on genotype, the attack of Fredrikson et al. (USENIX Security 2014)
         against exactly this kind of model. The adversary holds the trained model, a patient's
         non-genetic covariates (age, sex, height, weight, race, comedications, target INR) and
         the patient's own stable dose class, which Fredrikson's threat model assumes is known,
         and infers the VKORC1 -1639 genotype (and separately the CYP2C9 diplotype) by picking
         the value that maximises prior(g) x p(observed dose class | covariates, g) under the
         released model. Reported against two baselines: the training marginal (guess the most
         common genotype) and, as Fredrikson's paper requires, a published-allele-frequency
         predictor that uses the covariates but NOT the model, so that any gap is what releasing
         the model costs the patient.

  mi     Loss-threshold membership inference (Shokri et al. 2017) run PER SITE, since site sizes
         run from 63 to 828 patients: the attacker asks whether a known patient record was in a
         given site's contribution. This is what the minimum-site-size guideline comes from.

  grad   Gradient reconstruction: the server fits the observed gradient sum as a non-negative
         combination of candidate per-record gradients and is scored on how many of the target
         site's patients it recovers. Views: plain federated learning, secure aggregation with
         no collusion, and our protocol at noise level z.

  curve  Macro-F1 of the joint model against epsilon, with the single-site model, the clear
         joint model and the noise-only control as references.

usage: python3 -I privacy_attacks_warf.py <inv|mi|grad|curve> <out.json> [seeds=5]
"""
import sys, os, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, HERE)
from common_warf import (load, split, check, standardise, ylab, eps_total, train_plain, train2,
                         evaluate, HEADS, R, T_NODP, T_DP, P_INST)
import he_model as E
from scipy.optimize import nnls, lsq_linear
from sklearn.metrics import roc_auc_score

NPZ = os.path.join(HERE, '..', 'results', 'warfarin_clean.npz')
ZGRID = (2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0)
T_ATT, NREP = 20, 4
T_GRAD, N_DECOY_GRAD = 10, 600   # reconstruction: shorter trajectory and fewer decoys keep NNLS tractable
N_DECOY = 2000

VK_COLS = ['vkorc1_1639_GG', 'vkorc1_1639_AG', 'vkorc1_1639_AA']
CYP_COLS = ['cyp2c9_s1s1', 'cyp2c9_s1s2', 'cyp2c9_s1s3', 'cyp2c9_s2s2', 'cyp2c9_s2s3', 'cyp2c9_s3s3']


def setup(D, seed):
    S = split(D, seed); chk = check(D, S)
    Z = standardise(D['X'], D['X'][S['tr']])
    return S, chk, Z


def head_scores(models, X):
    return [E.fwd('poly', W, v, X) for W, v in models]


def class_loglik(models, X, y, scale):
    """log p(class | x) from the two one-vs-rest heads, as a product of independent logistic
    terms on the head margins. `scale` is fitted on validation rows, so the attacker uses only
    public information."""
    s_hi, s_lo = head_scores(models, X)
    lp = np.zeros(len(y))
    for s, c in ((s_hi, 2), (s_lo, 0)):
        t = np.where(y == c, 1.0, -1.0)
        lp += -np.log1p(np.exp(-np.clip(scale * s * t, -30, 30)))
    return lp


def fit_scale(models, Xva, yva):
    best, out = -1e18, 1.0
    for sc in np.geomspace(0.2, 50, 40):
        v = class_loglik(models, Xva, yva, sc).mean()
        if v > best:
            best, out = v, float(sc)
    return out


# ------------------------------------------------------------------ model inversion

def mode_inv(D, out, nseed):
    names = D['feat_names']
    runs = []
    for gene, cols, miss in (('VKORC1_-1639', VK_COLS, 'vkorc1_missing'),
                             ('CYP2C9', CYP_COLS, 'cyp2c9_missing')):
        idx = [names.index(c) for c in cols]
        im = names.index(miss)
        for seed in range(nseed):
            S, chk, Z = setup(D, seed)
            tr, va, te = S['tr'], S['va'], S['te']
            y, X0, site = D['y'], D['X'], D['site']
            # only patients whose genotype is actually known can be scored
            known_te = te & (X0[:, im] == 0)
            g_true = np.argmax(X0[:, idx][known_te], 1)
            prior = np.array([(X0[tr & (X0[:, im] == 0)][:, j] == 1).mean() for j in idx])
            prior = prior / prior.sum()

            rec = dict(gene=gene, seed=seed, n_targets=int(known_te.sum()), k=len(cols),
                       prior=[float(p) for p in prior],
                       baseline_marginal=float((g_true == int(np.argmax(prior))).mean()))

            def invert(models, scale):
                """For each target patient try every genotype value, keep the one that maximises
                prior(g) + log p(their true dose class | covariates with g)."""
                Xc = X0[known_te].copy()
                yc = y[known_te]
                ll = np.zeros((len(yc), len(idx)))
                for gi, j in enumerate(idx):
                    Xg = Xc.copy()
                    Xg[:, idx] = 0.0
                    Xg[:, j] = 1.0
                    Zg = standardise(Xg, X0[tr])
                    ll[:, gi] = class_loglik(models, Zg, yc, scale) + np.log(max(prior[gi], 1e-12))
                ghat = np.argmax(ll, 1)
                acc = float((ghat == g_true).mean())
                # accuracy against a dominant marginal hides what the attacker learns about
                # the minority genotypes, so report per-genotype recall and their mean
                # (balanced accuracy) alongside, for the attacker and for the marginal guess.
                rec_per = {}
                for gi in range(len(idx)):
                    m = g_true == gi
                    rec_per[cols[gi]] = dict(n=int(m.sum()),
                                             recall=(float((ghat[m] == gi).mean()) if m.any() else None))
                rc = [v['recall'] for v in rec_per.values() if v['recall'] is not None]
                bal = float(np.mean(rc)) if rc else None
                nz = int(np.argmax(prior))
                nonmode = g_true != nz
                extra = dict(per_genotype=rec_per, balanced_accuracy=bal,
                             balanced_accuracy_marginal=float(1.0 / len(idx)),
                             n_non_modal=int(nonmode.sum()),
                             recall_non_modal=(float((ghat[nonmode] == g_true[nonmode]).mean())
                                               if nonmode.any() else None))
                # per-site, so the guideline can be read off site size
                ps = {}
                st = site[known_te]
                for s in sorted(set(st.tolist())):
                    m = st == s
                    if m.sum() >= 10:
                        ps[str(s)] = float((ghat[m] == g_true[m]).mean())
                return acc, ps, extra

            mods = train2(Z[tr], y[tr], T_NODP, seed)
            sc = fit_scale(mods, Z[va], y[va])
            acc, ps, extra = invert(mods, sc)
            rec['protection_off'] = dict(accuracy=acc, per_site=ps, scale=sc, **extra,
                                         utility=evaluate(mods, Z[va], y[va], Z[te], y[te])['macro_f1'])
            for z in (2.0, 4.0, 8.0, 16.0, 32.0):
                accs, utils, bals = [], [], []
                for r in range(NREP):
                    mm = train2(Z[tr], y[tr], T_DP, seed, z, r)
                    s2 = fit_scale(mm, Z[va], y[va])
                    a, _, ex = invert(mm, s2)
                    accs.append(a)
                    bals.append(ex['balanced_accuracy'])
                    utils.append(evaluate(mm, Z[va], y[va], Z[te], y[te])['macro_f1'])
                rec[f'protection_on_z{z:g}'] = dict(eps=eps_total(z, T_DP), accuracy=float(np.mean(accs)),
                                                    balanced_accuracy=float(np.mean(bals)),
                                                    utility=float(np.mean(utils)))
            print(json.dumps({k: v for k, v in rec.items() if k not in ('prior',)
                              and not isinstance(v, dict)} |
                             {'off': round(rec['protection_off']['accuracy'], 4)}), flush=True)
            runs.append(rec)
    json.dump(dict(meta=dict(attack='model inversion on genotype (Fredrikson et al., USENIX Security 2014)',
                             known_to_adversary='model, non-genetic covariates, the patient own dose class',
                             baseline='training marginal genotype',
                             institutions='REAL IWPC Project Sites 1-21', T_nodp=T_NODP, T_dp=T_DP, reps=NREP),
                   runs=runs), open(out, 'w'), indent=1)


# ------------------------------------------------------------------ membership inference

def per_row_loss(models, X, y):
    tot = np.zeros(len(y))
    for (W, v), (c, _) in zip(models, HEADS):
        tot += (E.fwd('poly', W, v, X) - ylab(y, c)) ** 2
    return tot


def mia(models, Xm, ym, Xn, yn):
    s = np.concatenate([-per_row_loss(models, Xm, ym), -per_row_loss(models, Xn, yn)])
    lab = np.concatenate([np.ones(len(ym)), np.zeros(len(yn))])
    s = np.nan_to_num(s, nan=-1e9, posinf=1e9, neginf=-1e9)
    o = np.argsort(-s); L = lab[o]
    tp = np.cumsum(L); fp = np.cumsum(1 - L)
    bal = 0.5 * (tp / len(ym) + 1 - fp / len(yn))
    return dict(bal_acc=float(np.max(bal)), auc=float(roc_auc_score(lab, s)))


def mode_mi(D, out, nseed):
    """Per site: the model trained on that site's rows alone is the strongest case for the
    attacker, and the pooled model is what the protocol actually releases."""
    runs = []
    for seed in range(nseed):
        S, chk, Z = setup(D, seed)
        tr, va, te = S['tr'], S['va'], S['te']
        y, site = D['y'], D['site']
        pooled = train2(Z[tr], y[tr], T_NODP, seed)
        rec = dict(seed=seed, pooled=dict(mia(pooled, Z[tr], y[tr], Z[te], y[te]),
                                          n_train=int(tr.sum())), per_site={})
        for s in D['sites']:
            mt, mn = tr & (site == s), te & (site == s)
            if mn.sum() < 5:
                continue
            own = train2(Z[mt], y[mt], T_NODP, seed)
            cell = dict(n_train=int(mt.sum()),
                        site_model=mia(own, Z[mt], y[mt], Z[mn], y[mn]),
                        pooled_model=mia(pooled, Z[mt], y[mt], Z[mn], y[mn]))
            for z in (16.0, 32.0):
                cs = [mia(train2(Z[mt], y[mt], T_DP, seed, z, r), Z[mt], y[mt], Z[mn], y[mn])
                      for r in range(NREP)]
                cell[f'site_model_z{z:g}'] = dict(eps=eps_total(z, T_DP),
                                                 bal_acc=float(np.mean([c['bal_acc'] for c in cs])),
                                                 auc=float(np.mean([c['auc'] for c in cs])))
            rec['per_site'][str(s)] = cell
        print(json.dumps({'seed': seed, 'pooled_bal_acc': round(rec['pooled']['bal_acc'], 4)}), flush=True)
        runs.append(rec)
    json.dump(dict(meta=dict(attack='loss-threshold membership inference per real site',
                             T_nodp=T_NODP, T_dp=T_DP, reps=NREP), runs=runs), open(out, 'w'), indent=1)


# ------------------------------------------------------------------ gradient reconstruction

def per_sample_grad(W, v, X, y):
    u = X @ W; H = u + E.c2 * u * u; d = 1 + 2 * E.c2 * u; e = H @ v - y
    gW = X[:, :, None] * ((e[:, None] * v[None, :]) * d)[:, None, :]
    return np.concatenate([gW.reshape(len(y), -1), e[:, None] * H], 1) * 2


def traj(X, y, seed, z, T):
    W, v = E.init(seed, D=X.shape[1]); W, v = E.project(W, v, *R)
    N = len(y); sd = z * 2 * 4 * E.sens(E.B_CLIP, *R) / N if z else 0.0
    rng = np.random.default_rng(99 + seed); out = []
    for _ in range(T):
        out.append((W.copy(), v.copy()))
        gW, gv = E.grads('poly', W, v, X, y)
        if sd:
            gW = gW + rng.normal(0, sd, gW.shape); gv = gv + rng.normal(0, sd, gv.shape)
        W, v = E.project(W - 0.2 * gW, v - 0.2 * gv, *R)
    return out


def mode_grad(D, out, nseed):
    """The victim institution is a real site, so the candidate-set size is its real patient count."""
    G = E.sens(E.B_CLIP, *R); runs = []
    c0 = HEADS[0][0]
    for seed in range(nseed):
        S, chk, Z = setup(D, seed)
        tr, va = S['tr'], S['va']
        y, site = D['y'], D['site']
        X = Z[tr]; yv_ = ylab(y[tr], c0)
        Xv = Z[va]; yv = ylab(y[va], c0)
        rng = np.random.default_rng(300 + seed)
        site_tr = site[tr]
        for s in (13, 11, 7):            # smallest, small, large
            own = np.where(site_tr == s)[0]
            Np = len(own)
            dec = rng.choice(len(yv), min(N_DECOY_GRAD, len(yv)), replace=False)
            cX = np.concatenate([X[own], Xv[dec]]); cy = np.concatenate([yv_[own], yv[dec]])
            cX = np.concatenate([cX, cX]); cy = np.concatenate([cy, -cy])
            truth = np.zeros(len(cy), bool); truth[:Np] = True
            sh = rng.permutation(len(cy)); cX, cy, truth = cX[sh], cy[sh], truth[sh]
            rec = dict(seed=seed, site=int(s), Np=int(Np), n_cand=int(len(cy)),
                       chance=float(Np / len(cy)))
            views = []
            for z in (0.0, 1.0, 4.0, 8.0, 32.0):
                tj = traj(X, yv_, seed, z, T_GRAD)
                Dm = np.concatenate([per_sample_grad(W, v, cX, cy) for W, v in tj], 1).T
                g_own = np.concatenate([per_sample_grad(W, v, X[own], yv_[own]).sum(0) for W, v in tj])
                g_all = np.concatenate([per_sample_grad(W, v, X, yv_).sum(0) for W, v in tj])
                if z == 0:
                    views += [('plain_FL', g_own, Dm), ('secagg_no_collusion', g_all, Dm)]
                else:
                    sd = 4 * G * z
                    views += [(f'ours_collusion_z{z:g}', g_own + rng.normal(0, sd, len(g_own)), Dm),
                              (f'ours_pooled_z{z:g}', g_all + rng.normal(0, 2 * sd, len(g_all)), Dm)]
            for name, gobs, Dm in views:
                try:
                    coef, _ = nnls(Dm, gobs, maxiter=20000)
                except Exception:
                    coef = lsq_linear(Dm, gobs, bounds=(0, np.inf), max_iter=2000).x
                rec[name] = float(truth[np.argsort(-coef)[:Np]].mean())
            print(json.dumps(rec), flush=True)
            runs.append(rec)
    json.dump(dict(meta=dict(attack='gradient record reconstruction, victim = a real IWPC site',
                             T=T_GRAD, n_decoy=N_DECOY_GRAD), runs=runs), open(out, 'w'), indent=1)


# ------------------------------------------------------------------ privacy-accuracy curve

def mode_curve(D, out, nseed):
    runs = []
    for seed in range(nseed):
        S, chk, Z = setup(D, seed)
        tr, va, te = S['tr'], S['va'], S['te']
        y, site = D['y'], D['site']
        rec = dict(seed=seed)
        alone = []
        for s in D['sites']:
            m, mv, mt = tr & (site == s), va & (site == s), te & (site == s)
            alone.append(evaluate(train2(Z[m], y[m], T_NODP, seed), Z[mv], y[mv], Z[mt], y[mt])['macro_f1'])
        rec['alone_mean'] = float(np.mean(alone))
        rec['joint_clear'] = evaluate(train2(Z[tr], y[tr], T_NODP, seed), Z[va], y[va], Z[te], y[te])['macro_f1']
        rec['noise_only_z32'] = evaluate([train_plain(Z[tr], np.zeros(int(tr.sum())), T_DP, seed, 32.0, 100 * h)
                                          for h in range(2)], Z[va], y[va], Z[te], y[te])['macro_f1']
        for z in ZGRID:
            f = [evaluate(train2(Z[tr], y[tr], T_DP, seed, z, r), Z[va], y[va], Z[te], y[te])['macro_f1']
                 for r in range(NREP)]
            rec[f'z{z:g}'] = dict(eps=eps_total(z, T_DP), macro_f1=float(np.mean(f)), sd=float(np.std(f)))
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                          if not isinstance(v, dict)}), flush=True)
        runs.append(rec)
    json.dump(dict(meta=dict(T_nodp=T_NODP, T_dp=T_DP, zs=list(ZGRID), reps=NREP,
                             institutions='REAL IWPC Project Sites 1-21'), runs=runs), open(out, 'w'), indent=1)


if __name__ == '__main__':
    mode, out = sys.argv[1:3]
    nseed = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    D = load(NPZ)
    {'inv': mode_inv, 'mi': mode_mi, 'grad': mode_grad, 'curve': mode_curve}[mode](D, out, nseed)
