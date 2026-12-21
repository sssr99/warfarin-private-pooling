"""Cost of the reference design (secure aggregation + distributed DP noise) on this cohort.

usage: python3 -I exp_secagg_cost_warf.py <warfarin_clean.npz> <out.json>

Measures what the paper compares the encrypted protocol against: one local full-batch gradient
per site per step in plaintext, and the bytes each site sends for one masked aggregate. Masks
are pairwise one-time pads of the same length as the payload (Bonawitz et al., 2017), so the
transmitted vector is the payload itself; the mask setup is one round per training run, not per
step. Everything is reported per step per head, to line up with the encrypted table.
"""
import sys, os, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import he_model as E  # noqa: E402

R = (0.5, 0.5)
T, HEADS = 100, 2


def main(npz, out):
    D = np.load(npz, allow_pickle=True)
    X, y = D['X'], D['y']
    site = D['site']
    rng = np.random.default_rng(0)
    tr = rng.random(len(y)) < 0.70
    Z = np.concatenate([np.clip((X - X[tr].mean(0)) / np.where(X[tr].std(0) < 1e-9, 1, X[tr].std(0)), -4, 4),
                        np.ones((len(y), 1))], 1)
    d = Z.shape[1]
    W, v = E.init(0, D=d)
    W, v = E.project(W, v, *R)
    ypm = np.where(y == 2, 1.0, -1.0)

    # one site's local full-batch gradient, timed over its own patients
    per_site = {}
    for s in sorted(set(site.tolist())):
        m = tr & (site == s)
        reps = 200
        t0 = time.perf_counter()
        for _ in range(reps):
            E.grads('poly', W, v, Z[m], ypm[m])
        per_site[str(s)] = dict(n=int(m.sum()), sec_per_gradient=(time.perf_counter() - t0) / reps)
    # the pooled gradient, for reference (what the encrypted server computes)
    reps = 100
    t0 = time.perf_counter()
    for _ in range(reps):
        E.grads('poly', W, v, Z[tr], ypm[tr])
    sec_pooled = (time.perf_counter() - t0) / reps

    n_param = W.size + v.size                      # per head
    payload_bytes = n_param * 8                    # float64 gradient vector, per site per step
    res = dict(
        d_features=int(d), n_params_per_head=int(n_param), n_train=int(tr.sum()),
        sec_local_gradient_max=max(c['sec_per_gradient'] for c in per_site.values()),
        sec_local_gradient_median=float(np.median([c['sec_per_gradient'] for c in per_site.values()])),
        sec_pooled_gradient=sec_pooled,
        bytes_up_per_site_step=int(payload_bytes),
        bytes_down_per_site_step=int(payload_bytes),
        mb_up_all_sites_run=float(payload_bytes * len(per_site) * T * HEADS / 1e6),
        sec_server_sum_per_step=float(len(per_site) * n_param * 8 / 1e9),  # a vector add, ~memory bound
        per_site=per_site, T=T, heads=HEADS)
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'per_site'}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
