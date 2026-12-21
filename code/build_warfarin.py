"""Build the IWPC warfarin dose-class dataset: features, 3 dose classes, real site ids.

usage: python3 -I build_warfarin.py <iwpc_data_7_3_09_revised.xls> <out_dir>

Output: <out_dir>/warfarin_clean.npz with
  X    (N, d)   float64 standardised-later raw features (standardisation happens per split)
  y    (N,)     int     0 = low (<21 mg/week), 1 = medium (21-49), 2 = high (>49)
  site (N,)     int     Project Site id, 1..21 (the real clinical sites)
  dose (N,)     float   therapeutic dose, mg/week (kept for regression baselines)
  feat_names    list of column names
Rows without a therapeutic dose are dropped. Nothing else is imputed away silently: missing
numeric values are mean-filled and flagged with a companion missing-indicator column.

Feature groups (all public clinical/genetic variables used by the IWPC pharmacogenetic
algorithm, NEJM 2009 360:753, plus the ones its clinical algorithm uses):
  age decade, height, weight, BMI; sex; race (OMB, 4 levels); enzyme inducer (carbamazepine,
  phenytoin, rifampin); amiodarone; aspirin; statins; smoker; indication group; target INR;
  CYP2C9 consensus diplotype (6 levels); VKORC1 -1639 consensus (3 levels).
Genotype columns are the private variables of interest: they are the ones Fredrikson et al.
(USENIX Security 2014) recover by model inversion from a warfarin dosing model.
"""
import sys, os, json
import numpy as np
import xlrd

LOW_HI = (21.0, 49.0)  # mg/week class cuts, IWPC convention


def _num(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else np.nan
    except Exception:
        return np.nan


def main(xls_path, out_dir):
    book = xlrd.open_workbook(xls_path)
    sh = book.sheet_by_name('Subject Data')
    head = [str(c).strip() for c in sh.row_values(0)]
    col = {h: i for i, h in enumerate(head)}

    def g(name, r):
        return sh.cell_value(r, col[name])

    rows = []
    for r in range(1, sh.nrows):
        if not any(str(v).strip() for v in sh.row_values(r)):
            continue
        dose = _num(g('Therapeutic Dose of Warfarin', r))
        site = _num(g('Project Site', r))
        if not np.isfinite(dose) or dose <= 0 or not np.isfinite(site):
            continue
        rows.append(r)

    feats, names = [], None
    y, site_id, dose_v = [], [], []

    AGE_MID = {'10 - 19': 1, '20 - 29': 2, '30 - 39': 3, '40 - 49': 4, '50 - 59': 5,
               '60 - 69': 6, '70 - 79': 7, '80 - 89': 8, '90+': 9}
    CYP = ['*1/*1', '*1/*2', '*1/*3', '*2/*2', '*2/*3', '*3/*3']
    VK = ['G/G', 'A/G', 'A/A']
    RACE = ['White', 'Black or African American', 'Asian', 'Unknown']

    def onehot(val, levels):
        v = [0.0] * len(levels)
        if val in levels:
            v[levels.index(val)] = 1.0
        return v

    def flag(val):
        """IWPC coding: 1 = taking, 0 = not taking, blank = unknown."""
        f = _num(val)
        return (1.0 if f == 1 else 0.0), (0.0 if np.isfinite(f) else 1.0)

    for r in rows:
        age = AGE_MID.get(str(g('Age', r)).strip(), np.nan)
        h = _num(g('Height (cm)', r))
        w = _num(g('Weight (kg)', r))
        bmi = w / ((h / 100.0) ** 2) if np.isfinite(h) and np.isfinite(w) and h > 0 else np.nan
        sex = str(g('Gender', r)).strip().lower()
        race = str(g('Race (OMB)', r)).strip()
        cyp = str(g('CYP2C9 consensus', r)).strip()
        vk = str(g('VKORC1 -1639 consensus', r)).strip()
        tinr = _num(g('Target INR', r))

        inducer = 0.0
        for c in ('Carbamazepine (Tegretol)', 'Phenytoin (Dilantin)', 'Rifampin or Rifampicin'):
            if _num(g(c, r)) == 1:
                inducer = 1.0
        amio, amio_m = flag(g('Amiodarone (Cordarone)', r))
        asp, asp_m = flag(g('Aspirin', r))
        statin = 0.0
        for c in ('Simvastatin (Zocor)', 'Atorvastatin (Lipitor)', 'Fluvastatin (Lescol)',
                  'Lovastatin (Mevacor)', 'Pravastatin (Pravachol)', 'Rosuvastatin (Crestor)'):
            if _num(g(c, r)) == 1:
                statin = 1.0
        smoke, smoke_m = flag(g('Current Smoker', r))
        dm, _ = flag(g('Diabetes', r))
        chf, _ = flag(g('Congestive Heart Failure and/or Cardiomyopathy', r))
        valve, _ = flag(g('Valve Replacement', r))

        row, nm = [], []

        def add(v, n):
            row.append(v)
            nm.append(n)

        add(age, 'age_decade')
        add(h, 'height_cm')
        add(w, 'weight_kg')
        add(bmi, 'bmi')
        add(tinr, 'target_inr')
        add(1.0 if sex == 'female' else 0.0, 'female')
        add(0.0 if sex in ('male', 'female') else 1.0, 'sex_missing')
        for v, n in zip(onehot(race, RACE), RACE):
            add(v, 'race_' + n.split()[0].lower())
        for v, n in zip(onehot(cyp, CYP), CYP):
            add(v, 'cyp2c9_' + n.replace('/', '').replace('*', 's'))
        add(0.0 if cyp in CYP else 1.0, 'cyp2c9_missing')
        for v, n in zip(onehot(vk, VK), VK):
            add(v, 'vkorc1_1639_' + n.replace('/', ''))
        add(0.0 if vk in VK else 1.0, 'vkorc1_missing')
        add(inducer, 'enzyme_inducer')
        add(amio, 'amiodarone'); add(amio_m, 'amiodarone_missing')
        add(asp, 'aspirin'); add(asp_m, 'aspirin_missing')
        add(statin, 'statin')
        add(smoke, 'smoker'); add(smoke_m, 'smoker_missing')
        add(dm, 'diabetes'); add(chf, 'chf_cardiomyopathy'); add(valve, 'valve_replacement')

        if names is None:
            names = nm
        feats.append(row)
        d = _num(g('Therapeutic Dose of Warfarin', r))
        dose_v.append(d)
        y.append(0 if d < LOW_HI[0] else (2 if d > LOW_HI[1] else 1))
        site_id.append(int(_num(g('Project Site', r))))

    X = np.array(feats, float)
    # mean-fill the continuous columns, with an indicator so the model sees the missingness
    cont = [names.index(c) for c in ('age_decade', 'height_cm', 'weight_kg', 'bmi', 'target_inr')]
    extra, extra_names = [], []
    for j in cont:
        m = ~np.isfinite(X[:, j])
        extra.append(m.astype(float))
        extra_names.append(names[j] + '_missing')
        X[m, j] = np.nanmean(X[~m, j])
    X = np.concatenate([X, np.array(extra).T], 1)
    names = names + extra_names
    assert np.isfinite(X).all()

    y = np.array(y, int)
    site = np.array(site_id, int)
    dose = np.array(dose_v, float)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, 'warfarin_clean.npz'),
                        X=X, y=y, site=site, dose=dose, feat_names=np.array(names))

    audit = {
        'source_file': os.path.basename(xls_path),
        'n_subjects_in_file': sh.nrows - 1,
        'n_kept': int(len(y)),
        'dropped_no_dose': int((sh.nrows - 1) - len(y)),
        'n_features': int(X.shape[1]),
        'class_cuts_mg_per_week': {'low': '<21', 'medium': '21-49', 'high': '>49'},
        'class_counts': {str(k): int((y == k).sum()) for k in (0, 1, 2)},
        'n_sites': int(len(set(site.tolist()))),
        'site_sizes': {str(s): int((site == s).sum()) for s in sorted(set(site.tolist()))},
        'site_class_frac': {str(s): [round(float(((y == k) & (site == s)).mean() * len(y) / max((site == s).sum(), 1)), 4)
                                     for k in (0, 1, 2)] for s in sorted(set(site.tolist()))},
        'genotype_coverage': {
            'cyp2c9_known': int((X[:, names.index('cyp2c9_missing')] == 0).sum()),
            'vkorc1_known': int((X[:, names.index('vkorc1_missing')] == 0).sum()),
        },
        'feat_names': names,
    }
    with open(os.path.join(out_dir, 'build_audit.json'), 'w') as f:
        json.dump(audit, f, indent=1)
    print(json.dumps({k: v for k, v in audit.items() if k != 'feat_names'}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
