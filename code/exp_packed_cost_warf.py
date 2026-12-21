"""What the weight ciphertext layout costs: one ciphertext per scalar weight, or one for all.

usage: python3 -I exp_packed_cost_warf.py <out.json>

The training runs upload each weight entry as its own ciphertext, broadcast over all slots, so
the server can multiply it slot-wise against the data ciphertexts. That is 160 ciphertexts per
step for a 39x4 + 4 model. All 160 entries fit in a single ciphertext at this ring degree; the
server then has to extract each entry before it can use it, which costs a masked multiplication
and a rotation sum per entry. This script measures both sides of that trade at the paper's own
CKKS parameters, so the cost comparison in Section 5.4 can quote the layout the protocol
specifies rather than the one the runner used.
"""
import sys, os, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import he_model as E  # noqa: E402

NS, LEVELS, REPS = 8192, 6, 5
D_FEAT, H = 39, 4


def main(out):
    import tenseal as ts
    ctx = E.ctx_make(LEVELS)
    n_entries = D_FEAT * H + H
    rng = np.random.default_rng(0)

    broadcast = ts.ckks_vector(ctx, [0.3] * NS)
    bytes_one = len(broadcast.serialize())
    packed_vals = list(rng.normal(0, 0.3, n_entries)) + [0.0] * (NS - n_entries)
    packed = ts.ckks_vector(ctx, packed_vals)
    bytes_packed = len(packed.serialize())

    # server-side cost of recovering one broadcast entry from the packed ciphertext:
    # multiply by a one-hot plaintext mask, then a rotation sum over all slots
    t0 = time.time()
    for r in range(REPS):
        mask = [0.0] * NS
        mask[r] = 1.0
        _ = (packed * mask).sum()
    sec_extract = (time.time() - t0) / REPS

    res = dict(
        ring_degree=16384, levels=LEVELS, slots=NS, n_weight_entries=n_entries,
        bytes_per_ciphertext=bytes_one,
        mb_upload_unpacked_step=n_entries * bytes_one / 1e6,
        mb_upload_packed_step=bytes_packed / 1e6,
        sec_extract_per_entry=sec_extract,
        sec_extract_per_step=sec_extract * n_entries,
        reps=REPS, tenseal=ts.__version__)
    res['upload_reduction_factor'] = res['mb_upload_unpacked_step'] / res['mb_upload_packed_step']
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
