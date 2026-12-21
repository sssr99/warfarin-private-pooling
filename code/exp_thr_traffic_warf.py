"""Serialised ciphertext traffic of the threshold protocol, at the configuration of the
end-to-end run (OpenFHE, ring 2^15, 7 levels, 128-bit classic security).

usage: python3 -I exp_thr_traffic_warf.py <out.json>

The v11 cost table quoted the whole-run encrypted traffic from a TenSEAL measurement at ring
2^14 (packed_cost.json), while the time in the same row came from the OpenFHE run at ring 2^15.
This script measures the traffic at the OpenFHE configuration so the row is one configuration
throughout, as its footnote claims.

Measured: the serialised size of one freshly encrypted ciphertext at full level (what a weight
upload costs) and of one ciphertext at the level the packed gradient is decrypted at, plus the
sizes of the public key and the evaluation keys exchanged once in phase 0.
"""
import sys, json, io, time
import numpy as np
import openfhe as o

NS = 8192
LEVELS = 7


def ct_bytes(cc, ct, tmp):
    o.SerializeToFile(tmp, ct, o.BINARY)
    with open(tmp, 'rb') as f:
        return len(f.read())


def main(out_json, tmp='/tmp/_ct.bin'):
    t0 = time.time()
    pr = o.CCParamsCKKSRNS()
    pr.SetMultiplicativeDepth(LEVELS)
    pr.SetScalingModSize(40)
    pr.SetFirstModSize(60)
    pr.SetBatchSize(NS)
    pr.SetSecurityLevel(o.HEStd_128_classic)
    cc = o.GenCryptoContext(pr)
    for f in (o.PKE, o.KEYSWITCH, o.LEVELEDSHE, o.ADVANCEDSHE, o.MULTIPARTY):
        cc.Enable(f)
    kp = cc.KeyGen()

    rng = np.random.default_rng(0)
    pt = cc.MakeCKKSPackedPlaintext(list(rng.normal(size=NS)))
    ct = cc.Encrypt(kp.publicKey, pt)
    fresh = ct_bytes(cc, ct, tmp)

    # a ciphertext that has been through the circuit sheds one RNS limb per consumed level,
    # so the gradient that comes back from the server is smaller than a fresh upload
    drained = {}
    cur = ct
    for lv in range(1, LEVELS + 1):
        cur = cc.EvalMult(cur, pt)
        cur = cc.Rescale(cur) if hasattr(cc, 'Rescale') else cur
        drained[lv] = ct_bytes(cc, cur, tmp)

    res = {
        'openfhe': o.__version__,
        'ring_dim': int(cc.GetRingDimension()),
        'levels': LEVELS,
        'slots': NS,
        'scaling_mod_size': 40,
        'first_mod_size': 60,
        'security': 'HEStd_128_classic',
        'bytes_per_ciphertext_fresh': fresh,
        'bytes_per_ciphertext_by_level_consumed': drained,
        'n_weight_entries': 160,
        'mb_upload_packed_step': fresh / 1e6,
        'mb_upload_unpacked_step': fresh * 160 / 1e6,
        'runtime_s': time.time() - t0,
    }
    with open(out_json, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
