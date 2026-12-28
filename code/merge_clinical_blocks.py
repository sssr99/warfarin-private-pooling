"""Merge seed-blocks of exp_clinical_warf.py into one result file.

usage: python3 -I merge_clinical_blocks.py <out.json> <block1.json> <block2.json> ...

exp_clinical_warf.py runs a contiguous block of seeds (`<nseeds> <seed0>`). Running the block
20-39 as four blocks of five in parallel and merging them here gives exactly the same per-seed
values as one serial run of the same seeds -- each seed's split and initialisation come from
`np.random.default_rng(seed)` alone, so a seed does not depend on the ones before it. Only the
aggregates (mean, s.d., paired tests) are recomputed, from the concatenated per-seed values, with
the same formulas exp_clinical_warf.py uses.

Blocks must be disjoint and contiguous; the merged file records the seeds it contains.
"""
import sys
import json

import numpy as np
from scipy import stats


def paired(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    t, p = stats.ttest_rel(x, y)
    n = len(d)
    ci = (stats.t.interval(0.95, n - 1, loc=d.mean(), scale=stats.sem(d))
          if n > 1 and d.std() > 0 else (float(d.mean()), float(d.mean())))
    return {'mean_diff': float(d.mean()), 'ci95': [float(ci[0]), float(ci[1])],
            't': float(t), 'p': float(p),
            'cohens_dz': float(d.mean() / (d.std(ddof=1) + 1e-12))}


def main(out, *blocks):
    B = [json.load(open(b)) for b in blocks]
    B.sort(key=lambda r: r['seed0'])
    seeds = []
    for b in B:
        seeds += list(range(b['seed0'], b['seed0'] + b['seeds']))
    assert len(seeds) == len(set(seeds)), 'blocks overlap: %r' % seeds
    assert seeds == list(range(seeds[0], seeds[-1] + 1)), 'blocks are not contiguous: %r' % seeds

    res = {'seeds': len(seeds), 'seed0': seeds[0], 'seed_block': [seeds[0], seeds[-1]],
           'grid': B[0]['grid'],
           'n_features_full': B[0]['n_features_full'],
           'n_features_clinical_only': B[0]['n_features_clinical_only'],
           'genotype_columns_removed': B[0]['genotype_columns_removed'],
           'merged_from': [str(b) for b in blocks],
           'arms': {}, 'per_class_joint': [], 'confusion_joint': [],
           'ancestry': {'joint': {}, 'alone': {}},
           'runtime_s': round(sum(b['runtime_s'] for b in B), 1)}

    for b in B:
        res['per_class_joint'] += b['per_class_joint']
        res['confusion_joint'] += b['confusion_joint']

    for k in B[0]['arms']:
        per_seed = [v for b in B for v in b['arms'][k]['per_seed']]
        sites = B[0]['arms'][k]['per_site_mean'].keys()
        per_site = {}
        for s in sites:
            vals = [b['arms'][k]['per_site_mean'][s] for b in B
                    if b['arms'][k]['per_site_mean'][s] is not None]
            per_site[s] = float(np.mean(vals)) if vals else None
        res['arms'][k] = {'mean': float(np.mean(per_seed)), 'sd': float(np.std(per_seed)),
                          'per_seed': per_seed, 'per_site_mean': per_site}

    for arm in ('joint', 'alone'):
        for g in B[0]['ancestry'][arm]:
            per_seed = [v for b in B for v in b['ancestry'][arm][g]['per_seed']]
            res['ancestry'][arm][g] = {'mean': float(np.mean(per_seed)),
                                       'sd': float(np.std(per_seed)), 'per_seed': per_seed}

    G = res['arms']
    res['tests'] = {f'{a}_vs_{b}': paired(G[a]['per_seed'], G[b]['per_seed']) for a, b in
                    (('joint', 'alone'), ('joint', 'avgloc'), ('joint', 'fedavg_E1'),
                     ('joint', 'fedavg_E5'), ('joint', 'fedavg_E20'), ('fedavg_E1', 'avgloc'),
                     ('joint', 'joint_clinical_only'), ('joint', 'iwpc_pharmacogenetic'),
                     ('joint', 'logreg'))}
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({'seeds': res['seed_block'],
                      'joint': round(G['joint']['mean'], 4),
                      'alone': round(G['alone']['mean'], 4),
                      'gain': round(res['tests']['joint_vs_alone']['mean_diff'], 4),
                      'p': res['tests']['joint_vs_alone']['p']}, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
