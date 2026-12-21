"""End-to-end run of the *threshold* protocol in OpenFHE: real P-party keys, every phase of
Fig. 1 executed in one process, for a few steps at d = 39 features.

usage: python3 -I he_threshold_e2e.py <warfarin_clean.npz> <out.json> [P=21] [steps=5] [seed=0] [z=0]

This is the experiment that answers "you never ran the protocol you named". It executes, in
sequence and with real key shares: (0) collective key generation (public key chain,
relinearisation key, rotation/sum keys), (2) encrypted upload of the pooled training rows,
then per step (3a) weight encryption under the joint key, (3b) the server circuit and the sum
over sites, (3c) one encrypted Gaussian noise share per party when z > 0, and (3d) joint
decryption by all P parties (lead + main partial decryptions + fusion). The weights are
updated in the clear by the parties, projected and re-encrypted, exactly as in Algorithm S1.

Every step is compared against the plaintext reference trajectory that draws the same noise, so
the reported deviation is CKKS and threshold-decryption error alone. Phase timings are recorded
per phase, so the cost table can be reported at d = 39 rather than at the 32-feature
configuration measured previously.
"""
import sys, os, json, time
import numpy as np
import openfhe as o

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, HERE)
from common_warf import load, split, standardise, ylab, eps_total, train_plain, HEADS, LR, R, NS  # noqa: E402
import he_model as E  # noqa: E402

LEVELS = 6
C2 = E.c2


def keygen(cc, P):
    """(0) Collective key generation with P real key shares."""
    t = {}
    t0 = time.time()
    kps = [cc.KeyGen()]
    for _ in range(1, P):
        kps.append(cc.MultipartyKeyGen(kps[-1].publicKey))
    t['pk_chain_s'] = time.time() - t0

    t0 = time.time()
    ek = cc.KeySwitchGen(kps[0].secretKey, kps[0].secretKey)
    for p in range(1, P):
        ek2 = cc.MultiKeySwitchGen(kps[p].secretKey, kps[p].secretKey, ek)
        ek = cc.MultiAddEvalKeys(ek, ek2, kps[p].publicKey.GetKeyTag())
    tag = kps[-1].publicKey.GetKeyTag()
    parts = [cc.MultiMultEvalKey(kps[p].secretKey, ek, tag) for p in range(P - 1, -1, -1)]
    acc = parts[0]
    for q in parts[1:]:
        acc = cc.MultiAddEvalMultKeys(acc, q, tag)
    cc.InsertEvalMultKey([acc])
    t['relin_key_s'] = time.time() - t0

    t0 = time.time()
    cc.EvalSumKeyGen(kps[0].secretKey)
    sk = cc.GetEvalSumKeyMap(kps[0].secretKey.GetKeyTag())
    for p in range(1, P):
        s2 = cc.MultiEvalSumKeyGen(kps[p].secretKey, sk, kps[p].publicKey.GetKeyTag())
        sk = cc.MultiAddEvalSumKeys(sk, s2, kps[p].publicKey.GetKeyTag())
    cc.InsertEvalSumKey(sk)
    t['sum_keys_s'] = time.time() - t0
    return kps, t


def joint_decrypt(cc, kps, cts):
    """(3d) One joint decryption of a list of ciphertexts: lead + main shares + fusion."""
    lead = cc.MultipartyDecryptLead(cts, kps[0].secretKey)
    mains = [cc.MultipartyDecryptMain(cts, kps[p].secretKey) for p in range(1, len(kps))]
    out = []
    for i in range(len(cts)):
        pt = cc.MultipartyDecryptFusion([lead[i]] + [m[i] for m in mains])
        pt.SetLength(1)
        out.append(pt.GetRealPackedValue()[0])
    return out


def server_circuit(cc, ex, ey, EW, Ev, batch):
    """(3b) The paper's six-level circuit, with the derivative term formed before h."""
    d, H = len(ex), len(Ev)
    u = []
    for k in range(H):
        a = None
        for j in range(d):
            t = cc.EvalMult(ex[j], EW[j][k])
            a = t if a is None else cc.EvalAdd(a, t)
        u.append(a)
    g = [cc.EvalAdd(cc.EvalMult(cc.EvalMult(u[k], Ev[k]), 2 * C2), Ev[k]) for k in range(H)]
    Hk = [cc.EvalAdd(u[k], cc.EvalMult(cc.EvalMult(u[k], u[k]), C2)) for k in range(H)]
    yh = None
    for k in range(H):
        t = cc.EvalMult(Hk[k], Ev[k])
        yh = t if yh is None else cc.EvalAdd(yh, t)
    e = cc.EvalSub(yh, ey)
    gv = [cc.EvalSum(cc.EvalMult(e, Hk[k]), batch) for k in range(H)]
    gW = [[None] * H for _ in range(d)]
    for k in range(H):
        du = cc.EvalMult(e, g[k])
        for j in range(d):
            gW[j][k] = cc.EvalSum(cc.EvalMult(ex[j], du), batch)
    return gW, gv


def pack_entries(cc, cts, slots):
    """Pack one broadcast value per ciphertext into a single ciphertext, entry i in slot i:
    a one-hot plaintext mask per entry (one level) and a homomorphic sum. This is what the
    protocol specifies before joint decryption, so that a step needs one decryption and not
    one per gradient entry."""
    acc = None
    for i, ct in enumerate(cts):
        m = [0.0] * slots
        m[i] = 1.0
        t = cc.EvalMult(ct, cc.MakeCKKSPackedPlaintext(m))
        acc = t if acc is None else cc.EvalAdd(acc, t)
    return acc


def joint_decrypt_packed(cc, kps, ct, n):
    lead = cc.MultipartyDecryptLead([ct], kps[0].secretKey)
    mains = [cc.MultipartyDecryptMain([ct], kps[p].secretKey) for p in range(1, len(kps))]
    pt = cc.MultipartyDecryptFusion([lead[0]] + [m[0] for m in mains])
    pt.SetLength(n)
    return pt.GetRealPackedValue()[:n]


def main(npz, out, P=21, steps=5, seed=0, z=0.0, pack=0, levels=LEVELS):
    P, steps, seed, z, pack = int(P), int(steps), int(seed), float(z), int(pack)
    levels = int(levels)
    D = load(npz)
    S = split(D, seed)
    Z = standardise(D['X'], D['X'][S['tr']])
    X, yc = Z[S['tr']], D['y'][S['tr']]
    N, d = X.shape[0], X.shape[1]
    assert N <= NS, 'this script assumes one ciphertext per feature'

    pr = o.CCParamsCKKSRNS()
    pr.SetMultiplicativeDepth(levels)
    pr.SetScalingModSize(40)
    pr.SetFirstModSize(60)
    pr.SetBatchSize(NS)
    pr.SetSecurityLevel(o.HEStd_128_classic)
    cc = o.GenCryptoContext(pr)
    for f in (o.PKE, o.KEYSWITCH, o.LEVELEDSHE, o.ADVANCEDSHE, o.MULTIPARTY):
        cc.Enable(f)

    res = dict(P=P, steps=steps, seed=seed, z=z, packed=bool(pack), N=int(N), d=int(d),
               ring_dim=int(cc.GetRingDimension()), levels=levels, batch=NS,
               openfhe=getattr(o, '__version__', 'openfhe 1.6.1 python'))
    kps, tk = keygen(cc, P)
    res['phase0_keygen'] = tk
    print('keygen', json.dumps(tk), flush=True)

    pk = kps[-1].publicKey
    t0 = time.time()
    Xpad = np.zeros((NS, d)); Xpad[:N] = X
    ex = [cc.Encrypt(pk, cc.MakeCKKSPackedPlaintext(Xpad[:, j].tolist())) for j in range(d)]
    res['phase2_data_upload_s'] = time.time() - t0
    print('data upload %.1fs' % res['phase2_data_upload_s'], flush=True)

    sens = 4 * E.sens(E.B_CLIP, *R) / N
    heads = []
    for h, (cls, name) in enumerate(HEADS):
        yv = ylab(yc, cls)
        ypad = np.zeros(NS); ypad[:N] = yv
        ey = cc.Encrypt(pk, cc.MakeCKKSPackedPlaintext(ypad.tolist()))
        # plaintext reference with the same noise stream
        _, _, hist = train_plain(X, yv, steps, seed, z, 100 * h, hist=True)
        W, v = E.init(seed, D=d); W, v = E.project(W, v, *R)
        g = np.random.default_rng(10_000 * (100 * h + 1) + seed)
        sd = z * sens if z else 0.0
        tt = dict(weight_enc_s=[], server_s=[], noise_s=[], decrypt_s=[], dev=[])
        for t in range(steps):
            t1 = time.time()
            EW = [[cc.Encrypt(pk, cc.MakeCKKSPackedPlaintext([float(W[j, k])] * NS))
                   for k in range(W.shape[1])] for j in range(d)]
            Ev = [cc.Encrypt(pk, cc.MakeCKKSPackedPlaintext([float(v[k])] * NS)) for k in range(len(v))]
            tt['weight_enc_s'].append(time.time() - t1)

            t1 = time.time()
            gW, gv = server_circuit(cc, ex, ey, EW, Ev, NS)
            tt['server_s'].append(time.time() - t1)

            t1 = time.time()
            if z:
                # (3c) one encrypted Gaussian noise share per party per gradient entry. The
                # decrypted sum is scaled by 2/N below, so a share meant to land as N(0, sigma^2)
                # on the gradient is encrypted at sigma*N/2. P shares of variance sigma^2 give the
                # P*sigma^2 the accounting in Section 3.5 assumes.
                for p_ in range(P):
                    for k in range(len(gv)):
                        gv[k] = cc.EvalAdd(gv[k], cc.Encrypt(pk, cc.MakeCKKSPackedPlaintext(
                            [float(g.normal(0, sd)) * N / 2] * NS)))
                    for j in range(d):
                        for k in range(W.shape[1]):
                            gW[j][k] = cc.EvalAdd(gW[j][k], cc.Encrypt(pk, cc.MakeCKKSPackedPlaintext(
                                [float(g.normal(0, sd)) * N / 2] * NS)))
            tt['noise_s'].append(time.time() - t1)

            t1 = time.time()
            flat = [gW[j][k] for j in range(d) for k in range(W.shape[1])] + list(gv)
            if pack:
                one = pack_entries(cc, flat, NS)
                tt.setdefault('pack_s', []).append(time.time() - t1)
                t1 = time.time()
                vals = joint_decrypt_packed(cc, kps, one, len(flat))
            else:
                vals = joint_decrypt(cc, kps, flat)
            tt['decrypt_s'].append(time.time() - t1)
            Hh = W.shape[1]
            dW = np.array(vals[:d * Hh]).reshape(d, Hh) * (2 / N)
            dv = np.array(vals[d * Hh:]) * (2 / N)
            W, v = E.project(W - LR * dW, v - LR * dv, *R)
            dev = max(np.abs(W - hist[t][0]).max(), np.abs(v - hist[t][1]).max())
            tt['dev'].append(float(dev))
            print(f'{name} step {t+1}/{steps} server {tt["server_s"][-1]:.1f}s '
                  f'dec {tt["decrypt_s"][-1]:.1f}s dev {dev:.2e}', flush=True)
        heads.append(dict(name=name, worst_dev=float(max(tt['dev'])),
                          sec_weight_enc_step=float(np.mean(tt['weight_enc_s'])),
                          sec_server_step=float(np.mean(tt['server_s'])),
                          sec_noise_step=float(np.mean(tt['noise_s'])),
                          sec_joint_decrypt_step=float(np.mean(tt['decrypt_s'])),
                          sec_pack_step=(float(np.mean(tt['pack_s'])) if tt.get('pack_s') else None),
                          packed=bool(pack),
                          dev_per_step=tt['dev'],
                          W_final=W.tolist(), v_final=v.tolist(),
                          W_plain=hist[-1][0].tolist(), v_plain=hist[-1][1].tolist()))
        json.dump(dict(res, heads=heads), open(out, 'w'), indent=1)

    res['heads'] = heads
    res['worst_dev'] = max(hh['worst_dev'] for hh in heads)
    res['eps'] = eps_total(z, steps)
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'heads'}, indent=1), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
