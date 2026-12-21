"""IWPC warfarin dose classifier trained across the 21 real clinical sites under CKKS.

Model: the paper's projected polynomial network, unchanged (H = 4, two one-vs-rest heads,
6 CKKS levels, variant B circuit from code/v4/he_struct.py). Only the data changed.

usage:
  python3 -I he_warfarin.py plain <warfarin_clean.npz> <out.json> [seeds=5]   # DP sweep, plaintext
  python3 -I he_warfarin.py enc   <warfarin_clean.npz> <out.json> <seed> <T> [z]

The encrypted mode trains both heads on the same encrypted pooled rows, checks every step
against the plaintext reference (same noise stream, so the deviation measures CKKS error alone),
and reports prediction agreement between the encrypted and the plaintext centralised model.
"""
import sys, os, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, HERE)
from common_warf import (load, split, check, standardise, ylab, eps_total, train_plain, train2,
                         evaluate, HEADS, LR, R, T_NODP, T_DP, NS, LEVELS, P_INST)
import he_model as E

ZS = (2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0)
NREP = 4


def setup(D, seed):
    S = split(D, seed); chk = check(D, S)
    Z = standardise(D['X'], D['X'][S['tr']])
    return S, chk, Z


def mode_plain(D, out, nseed):
    from sklearn.linear_model import LogisticRegression
    runs = []
    for seed in range(nseed):
        t0 = time.time()
        S, chk, Z = setup(D, seed)
        tr, va, te = S['tr'], S['va'], S['te']
        y, site = D['y'], D['site']
        rec = dict(seed=seed, checks=chk)
        ev = lambda m: {k: v for k, v in evaluate(m, Z[va], y[va], Z[te], y[te], site[te]).items() if k != '_pred'}

        # one institution alone: every site trains its own model; reported as the mean over sites
        alone = []
        for s in D['sites']:
            m = tr & (site == s)
            mv = va & (site == s)
            mdl = train2(Z[m], y[m], T_NODP, seed)
            r = evaluate(mdl, Z[mv], y[mv], Z[te & (site == s)], y[te & (site == s)])
            alone.append(r['macro_f1'])
        rec['alone_per_site'] = {str(s): float(a) for s, a in zip(D['sites'], alone)}
        rec['alone_mean'] = float(np.mean(alone))

        rec['joint_clear'] = ev(train2(Z[tr], y[tr], T_NODP, seed))

        lr = LogisticRegression(max_iter=2000, class_weight='balanced').fit(Z[tr], y[tr])
        from sklearn.metrics import f1_score
        rec['joint_clear_logreg'] = dict(macro_f1=float(f1_score(y[te], lr.predict(Z[te]), average='macro')))

        for z in ZS:
            cells = [ev(train2(Z[tr], y[tr], T_DP, seed, z, r)) for r in range(NREP)]
            rec[f'joint_dp_z{z:g}'] = dict(eps=eps_total(z, T_DP), reps=cells)

        # no-learning control: same noise magnitude, no data gradient
        rec['noise_only_z32'] = ev([train_plain(Z[tr], np.zeros(int(tr.sum())), T_DP, seed, 32.0, 100 * h)
                                    for h in range(2)])
        rec['sec'] = round(time.time() - t0, 1)
        print(json.dumps({'seed': seed, 'alone_mean': round(rec['alone_mean'], 4),
                          'joint_clear': round(rec['joint_clear']['macro_f1'], 4),
                          'logreg': round(rec['joint_clear_logreg']['macro_f1'], 4),
                          'noise_only': round(rec['noise_only_z32']['macro_f1'], 4),
                          'sec': rec['sec']}), flush=True)
        runs.append(rec)
    json.dump(dict(meta=dict(model='two projected poly nets H=4, high-vs-rest and low-vs-rest',
                             institutions='REAL IWPC Project Sites 1-21', P=P_INST,
                             T_nodp=T_NODP, T_dp=T_DP, lr=LR, zs=list(ZS), reps=NREP,
                             thresholds='validation rows only', sign_check='validation rows only'),
                   runs=runs), open(out, 'w'), indent=1)


def mode_enc(D, out, seed, T, z):
    import tenseal as ts
    from he_server import server_grad_B6
    S, chk, Z = setup(D, seed)
    tr, va, te = S['tr'], S['va'], S['te']
    y, site = D['y'], D['site']
    X = Z[tr]; yc = y[tr]; N = len(yc); d = X.shape[1]
    nch = int(np.ceil(N / NS))
    Xpad = np.zeros((nch * NS, d)); Xpad[:N] = X
    ctx = E.ctx_make(LEVELS)
    t0 = time.time()
    ex = [[ts.ckks_vector(ctx, Xpad[c * NS:(c + 1) * NS, j].tolist()) for j in range(d)] for c in range(nch)]
    t_upload = time.time() - t0

    heads = []
    for h, (cls, name) in enumerate(HEADS):
        yv = ylab(yc, cls)
        ypad = np.zeros(nch * NS); ypad[:N] = yv          # padded rows contribute zero gradient
        ey = [ts.ckks_vector(ctx, ypad[k * NS:(k + 1) * NS].tolist()) for k in range(nch)]
        Wp, vp, hist = train_plain(X, yv, T, seed, z, 100 * h, hist=True)
        W, v = E.init(seed, D=d); W, v = E.project(W, v, *R)
        sd = z * 4 * E.sens(E.B_CLIP, *R) / N if z else 0.0
        g = np.random.default_rng(10_000 * (100 * h + 1) + seed)   # same stream as the plaintext run
        worst = 0.0; t_srv, t_enc, t_dec = [], [], []; up_bytes = 0
        for t in range(T):
            t1 = time.time()
            EW, Ev = E.enc_weights(ctx, W, v, NS)
            bW = [[c.serialize() for c in row] for row in EW]
            bv = [c.serialize() for c in Ev]
            del EW, Ev
            t_enc.append(time.time() - t1)
            up_bytes = sum(map(len, bv)) + sum(len(c) for r in bW for c in r)

            t1 = time.time(); gW = gv = None
            for k in range(nch):
                EW = [[ts.ckks_vector_from(ctx, c) for c in row] for row in bW]
                Ev = [ts.ckks_vector_from(ctx, c) for c in bv]
                a, b = server_grad_B6(ex[k], ey[k], EW, Ev)
                del EW, Ev
                if gW is None:
                    gW, gv = a, b
                else:
                    for j in range(len(a)):
                        for q in range(len(b)):
                            gW[j][q] += a[j][q]
                    for q in range(len(b)):
                        gv[q] += b[q]
                del a, b
            t_srv.append(time.time() - t1)

            t1 = time.time()
            dW = np.array([[gW[j][q].decrypt()[0] for q in range(len(gv))] for j in range(d)]) * (2 / N)
            dv = np.array([q.decrypt()[0] for q in gv]) * (2 / N)
            t_dec.append(time.time() - t1)
            if z:
                dW = dW + g.normal(0, sd * np.sqrt(P_INST), dW.shape)
                dv = dv + g.normal(0, sd * np.sqrt(P_INST), dv.shape)
            W, v = E.project(W - LR * dW, v - LR * dv, *R)
            dev = max(np.abs(W - hist[t][0]).max(), np.abs(v - hist[t][1]).max())
            worst = max(worst, dev)
            print(f"seed{seed} z{z} {name} it{t+1}/{T} srv {t_srv[-1]:.1f}s dev {dev:.1e}", flush=True)
        heads.append(dict(name=name, enc=(W, v), plain=(Wp, vp), worst_dev=float(worst),
                          sec_server_step=float(np.mean(t_srv)), sec_weight_enc_step=float(np.mean(t_enc)),
                          sec_decrypt_step=float(np.mean(t_dec)), MB_weight_upload_step=up_bytes / 1e6))

    e = evaluate([hh['enc'] for hh in heads], Z[va], y[va], Z[te], y[te], site[te])
    p = evaluate([hh['plain'] for hh in heads], Z[va], y[va], Z[te], y[te], site[te])
    agree = float((e['_pred'] == p['_pred']).mean())
    res = dict(seed=seed, z=z, T=T, N=N, d=d, chunks=nch, checks=chk,
               eps=eps_total(z, T), worst_dev=max(hh['worst_dev'] for hh in heads),
               enc={k: v for k, v in e.items() if k != '_pred'},
               plain={k: v for k, v in p.items() if k != '_pred'},
               agreement_enc_vs_plain=agree,
               heads=[{k: v for k, v in hh.items() if k not in ('enc', 'plain')} for hh in heads],
               sec_data_encrypt_once=float(t_upload), tenseal=ts.__version__,
               threads=os.environ.get('OMP_NUM_THREADS', 'default'))
    print(json.dumps({k: v for k, v in res.items() if k not in ('checks', 'heads')}), flush=True)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    mode, npz, out = sys.argv[1:4]
    D = load(npz)
    if mode == 'plain':
        mode_plain(D, out, int(sys.argv[4]) if len(sys.argv) > 4 else 5)
    else:
        mode_enc(D, out, int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]) if len(sys.argv) > 6 else 0.0)
