"""Generate every LaTeX table and fact of the warfarin paper from the stored results.

usage: python3 -I code/make_tables_warf.py [outdir]   (default: paper/tables_warf/)

No number is typed into the paper by hand: main.tex \\input{}s these files.
"""
import os, sys, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(HERE, '..')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(W, 'paper', 'tables_warf')
os.makedirs(OUT, exist_ok=True)


def J(p):
    with open(os.path.join(W, p)) as f:
        return json.load(f)


def w(name, text):
    with open(os.path.join(OUT, name), 'w') as f:
        f.write(text if text.endswith('\n') else text + '\n')


def ms(xs, nd=3):
    xs = list(xs)
    return f"{np.mean(xs):.{nd}f}$\\pm${np.std(xs):.{nd}f}"


build = J('results/build_audit.json')
pilot = J('results/pilot.json')
clin = J('results/clinical.json')
thr = J('results/threshold/e2e_P21_s100_packed.json')   # the full run, packed decryption
thr5 = J('results/threshold/e2e_P21_s5_z0.json')        # 5 steps, entry-wise decryption
sag = J('results/secagg_cost.json')
pak = J('results/packed_cost.json')
trf = J('results/thr_traffic.json')      # ciphertext size at the end-to-end run's own parameters
ceil = J('results/ceiling.json')
extra = J('results/extra.json')
tuned = J('results/tuned.json')          # grid-searched trees, target-INR ablation
inv = J('results/attacks/inversion.json')
_ibp = os.path.join(W, 'results/attacks/inv_baseline.json')
ib = J('results/attacks/inv_baseline.json') if os.path.exists(_ibp) else None
mi = J('results/attacks/mi.json')
cur = J('results/attacks/curve.json')
grad = J('results/attacks/grad.json')
he = {os.path.basename(p): J(os.path.relpath(p, W)) for p in sorted(glob.glob(os.path.join(W, 'results/he/enc_*.json')))}

facts = {}

# ---------------------------------------------------------------- dataset facts
facts['n_subjects'] = '{:,}'.format(build['n_kept']).replace(',', '{,}')
facts['n_sites'] = build['n_sites']
facts['n_features'] = build['n_features'] + 1          # + bias column added at standardisation
sz = {int(k): v for k, v in build['site_sizes'].items()}
facts['site_min'], facts['site_max'] = min(sz.values()), max(sz.values())
facts['site_median'] = int(np.median(list(sz.values())))
for _k, _c in (('class_low', '0'), ('class_med', '1'), ('class_high', '2')):
    facts[_k] = '{:,}'.format(build['class_counts'][_c]).replace(',', '{,}')
facts['cyp_known'] = build['genotype_coverage']['cyp2c9_known']
_D = np.load(os.path.join(W, 'results/warfarin_clean.npz'), allow_pickle=True)
_nm = [str(x) for x in _D['feat_names']]
facts['both_known'] = int(((_D['X'][:, _nm.index('cyp2c9_missing')] == 0) &
                           (_D['X'][:, _nm.index('vkorc1_missing')] == 0)).sum())
facts['vk_known'] = build['genotype_coverage']['vkorc1_known']
facts['n_seeds'] = clin['seeds']
facts['n_reps_attack'] = cur['meta']['reps']
# the spread of the high-dose class across sites: generated, because the hand-typed range in
# earlier versions (6-26%) matched no pair of sites in this file
_hi = [v[2] for v in build['site_class_frac'].values()]
facts['site_high_min'] = "%.0f\\%%" % (100 * min(_hi))
facts['site_high_max'] = "%.0f\\%%" % (100 * max(_hi))

# ---------------------------------------------------------------- Table 1: what pooling buys
# Every arm comes from clinical.json, which runs them all on the same splits, the same held-out
# patients and the ONE pre-specified threshold grid (quantiles 0.02-0.98).
C = clin['arms']
rows = [('Majority class (medium dose)', 'majority'),
        ('IWPC clinical algorithm, published', 'iwpc_clinical'),
        ('IWPC pharmacogenetic algorithm, published', 'iwpc_pharmacogenetic'),
        ('One site alone, own model', 'alone'),
        ('Average of the 21 local models, one-shot', 'avgloc'),
        ('Federated averaging, 5 rounds $\\times$ 20 local steps', 'fedavg_E20'),
        ('Federated averaging, 20 rounds $\\times$ 5 local steps', 'fedavg_E5'),
        ('Federated averaging, 100 rounds $\\times$ 1 local step$^{\\dagger}$', 'fedavg_E1'),
        ('Joint over all 21 sites (this protocol)', 'joint'),
        ('Joint, logistic regression (not encryptable)', 'logreg'),
        ('Joint, boosted trees, default settings (not encryptable)', 'hgb_tuned'),
        ('Joint, boosted trees, %d-point grid (not encryptable)' % tuned['grid_size'],
         'hgb_grid')]
C = dict(C)
C['hgb_tuned'] = dict(ceil['arms']['hgb_tuned'], per_site_mean={})
# the grid-searched ensemble, which is the baseline Section 5.1 argues against; printing only the
# default-hyperparameter one here is what made Table 1 and the text disagree in earlier versions
C['hgb_grid'] = dict(tuned['arms']['hgb_grid_thresholded'], per_site_mean={})
C['hgb'] = dict(ceil['arms']['hgb'], per_site_mean={})
C['rf'] = dict(ceil['arms']['rf'], per_site_mean={})
w('tab_pooling.tex', "\n".join(
    f"{lab} & {C[k]['mean']:.3f}$\\pm${C[k]['sd']:.3f} \\\\" for lab, k in rows))
for key, arm in (('fi_alone', 'alone'), ('fi_pooled', 'joint'), ('fi_avgloc', 'avgloc'),
                 ('fi_logreg', 'logreg'), ('fi_fedavg', 'fedavg_E1'),
                 ('fi_fedavg_five', 'fedavg_E5'), ('fi_fedavg_twenty', 'fedavg_E20'),
                 ('fi_joint_clin', 'joint_clinical_only'), ('fi_alone_clin', 'alone_clinical_only'),
                 ('fi_iwpc_pg', 'iwpc_pharmacogenetic'), ('fi_iwpc_clin', 'iwpc_clinical'),
                 ('fi_alone_narrow', 'alone_narrowgrid'), ('fi_joint_narrow', 'joint_narrowgrid')):
    facts[key] = f"{C[arm]['mean']:.3f}"
facts['gain_pool_vs_alone'] = f"{C['joint']['mean'] - C['alone']['mean']:.3f}"
facts['gain_pool_vs_avg'] = f"{C['joint']['mean'] - C['avgloc']['mean']:.3f}"
facts['gain_pool_vs_fedavg'] = f"{C['joint']['mean'] - C['fedavg_E1']['mean']:+.3f}"
facts['geno_drop'] = f"{C['joint']['mean'] - C['joint_clinical_only']['mean']:.3f}"
# correlation between a site's pooling gain and its training size (reported in the Results)
_gs = [(build['site_sizes'][s_], C['joint']['per_site_mean'][s_] - C['alone']['per_site_mean'][s_])
       for s_ in C['joint']['per_site_mean']
       if C['joint']['per_site_mean'][s_] is not None and C['alone']['per_site_mean'][s_] is not None]
facts['gain_size_corr'] = "%.2f" % float(np.corrcoef([a for a, _ in _gs], [b for _, b in _gs])[0, 1])

facts['pool_wins_sites'] = sum(1 for s_ in C['joint']['per_site_mean']
                               if C['joint']['per_site_mean'][s_] is not None
                               and C['joint']['per_site_mean'][s_] > C['alone']['per_site_mean'][s_])
facts['pool_loses'] = 21 - facts['pool_wins_sites']


def _ci(t):
    return "[$%+.3f$, $%+.3f$]" % tuple(clin['tests'][t]['ci95'])


def _pfmt(pv):
    # The relation is part of the macro, so the text writes "$p\\fX{}$" and can never
    # typeset "$p=<0.001$" (and a p-value is never rendered as the impossible "0.000").
    return ("=%.3f" % pv) if pv >= 0.001 else "<0.001"


def _p(t):
    return _pfmt(clin['tests'][t]['p'])


facts['ci_joint_alone'] = _ci('joint_vs_alone')
facts['p_joint_alone'] = _p('joint_vs_alone')
facts['ci_joint_fedavg'] = _ci('joint_vs_fedavg_E1')
facts['p_joint_fedavg'] = _p('joint_vs_fedavg_E1')
facts['ci_joint_avg'] = _ci('joint_vs_avgloc')
facts['p_joint_avg'] = _p('joint_vs_avgloc')
facts['p_geno'] = _p('joint_vs_joint_clinical_only')
facts['p_iwpc'] = _p('joint_vs_iwpc_pharmacogenetic')
facts['p_joint_fedavg_twenty'] = _p('joint_vs_fedavg_E20')
facts['gain_pool_vs_iwpc'] = f"{C['joint']['mean'] - C['iwpc_pharmacogenetic']['mean']:.3f}"

# ------------------------------------------------- Table: clinical evaluation of the joint model
pc = clin['per_class_joint']


def _pcm(c, m):
    return float(np.mean([r[str(c)][m] for r in pc]))


labels = {0: 'Low ($<21$\\,mg/week)', 1: 'Medium (21--49)', 2: 'High ($>49$)'}
w('tab_clin_class.tex', "\n".join(
    f"{labels[c]} & {int(np.mean([r[str(c)]['n'] for r in pc]))} & {_pcm(c, 'sensitivity'):.3f} & "
    f"{_pcm(c, 'specificity'):.3f} & {_pcm(c, 'f1'):.3f} \\\\" for c in (0, 1, 2)))
facts['high_sens'] = f"{_pcm(2, 'sensitivity'):.3f}"
facts['high_spec'] = f"{_pcm(2, 'specificity'):.3f}"
facts['low_sens'] = f"{_pcm(0, 'sensitivity'):.3f}"
facts['low_spec'] = f"{_pcm(0, 'specificity'):.3f}"
facts['opp_share'] = "%.1f\\%%" % (100 * float(np.mean([r['opposite_share_of_all'] for r in pc])))


def _ci_seeds(xs, nd=3):
    """95% CI of the mean over seeds (t, df = n-1). It covers split and initialisation
    variation, not patient-level sampling, and is labelled as such wherever it is printed."""
    xs = np.asarray(list(xs), dtype=float)
    if len(xs) < 2:
        return ''
    h = 2.776 * float(np.std(xs, ddof=1)) / np.sqrt(len(xs))    # t_{0.975, 4} = 2.776
    return "[%.*f, %.*f]" % (nd, xs.mean() - h, nd, xs.mean() + h)


facts['n_high_held'] = int(np.mean([r['2']['n'] for r in pc]))
facts['high_sens_ci'] = _ci_seeds([r['2']['sensitivity'] for r in pc])
facts['high_spec_ci'] = _ci_seeds([r['2']['specificity'] for r in pc])
facts['low_sens_ci'] = _ci_seeds([r['0']['sensitivity'] for r in pc])

anc_lab = {'race_white': 'White', 'race_black': 'Black or African American',
           'race_asian': 'Asian', 'race_unknown': 'Unknown or mixed'}
_gc = extra['group_counts']
_hc = extra['heldout_counts']
_n_all = '{:,}'.format(_gc['cohort_n']).replace(',', '{,}')
glines = [f"All features & {_n_all} & {C['alone']['mean']:.3f} & {C['joint']['mean']:.3f} & "
          f"{C['joint']['mean'] - C['alone']['mean']:+.3f} \\\\",
          f"Clinical covariates only & {_n_all} & {C['alone_clinical_only']['mean']:.3f} & "
          f"{C['joint_clinical_only']['mean']:.3f} & "
          f"{C['joint_clinical_only']['mean'] - C['alone_clinical_only']['mean']:+.3f} \\\\",
          "\\midrule"]
for g, lab in anc_lab.items():
    if g in clin['ancestry']['joint']:
        jm = clin['ancestry']['joint'][g]['mean']; am = clin['ancestry']['alone'][g]['mean']
        _ng = '{:,}'.format(_gc['cohort_by_race'][g]).replace(',', '{,}')
        _nh = int(round(_hc['by_race_mean'][g]))
        glines.append(f"{lab} & {_ng} ({_nh}) & {am:.3f} & {jm:.3f} & {jm - am:+.3f} \\\\")
        facts['anc_' + g.split('_')[1] + '_n'] = _ng
        facts['anc_' + g.split('_')[1] + '_nheld'] = str(_nh)
        facts['anc_' + g.split('_')[1] + '_joint'] = f"{jm:.3f}"
        facts['anc_' + g.split('_')[1] + '_gain'] = f"{jm - am:+.3f}"
w('tab_clin_group.tex', "\n".join(glines))

# --- within-ancestry pooling gains with their intervals and Holm-adjusted p (S2, Table S4).
# The main text states four subgroup gains as findings, so each gets the treatment every other
# comparison in the paper gets: paired on the seed over the stored per-seed values, a 95% interval,
# and a Holm adjustment over these four. They are their own family, not part of the main one; S3
# says why. Formed here rather than in exp_clinical_warf.py so that no experiment is re-run: the
# per-seed values these use are the ones already in results/clinical.json.
from scipy import stats as _anc_st                                           # noqa: E402

_anc_t = {}
for g in clin['ancestry']['joint']:
    _j = np.asarray(clin['ancestry']['joint'][g]['per_seed'], float)
    _a = np.asarray(clin['ancestry']['alone'][g]['per_seed'], float)
    _d = _j - _a
    _t, _p = _anc_st.ttest_rel(_j, _a)
    _ci = _anc_st.t.interval(0.95, len(_d) - 1, loc=_d.mean(), scale=_anc_st.sem(_d))
    _anc_t[g] = {'mean_diff': float(_d.mean()), 'ci95': [float(_ci[0]), float(_ci[1])],
                 't': float(_t), 'p': float(_p),
                 'wilcoxon_p': float(_anc_st.wilcoxon(_j, _a).pvalue)}
_anc_order = sorted(_anc_t, key=lambda g: _anc_t[g]['p'])
_anc_prev = 0.0
for _i, _g in enumerate(_anc_order):                      # Holm-Bonferroni over the four
    _anc_prev = min(1.0, max(_anc_prev, (len(_anc_order) - _i) * _anc_t[_g]['p']))
    _anc_t[_g]['p_holm'] = _anc_prev

alines = []
for g, lab in anc_lab.items():
    if g not in _anc_t:
        continue
    t = _anc_t[g]
    _lo, _hi = t['ci95']
    _key = 'anc_' + g.split('_')[1]
    facts[_key + '_ci'] = f"[${_lo:+.3f}$, ${_hi:+.3f}$]"
    facts[_key + '_pholm'] = "<0.001" if t['p_holm'] < 0.001 else f"={t['p_holm']:.3f}"
    _ng = '{:,}'.format(_gc['cohort_by_race'][g]).replace(',', '{,}')
    _nh = int(round(_hc['by_race_mean'][g]))
    alines.append(f"{lab} & {_ng} ({_nh}) & {t['mean_diff']:+.3f} & "
                  f"[${_lo:+.3f}$, ${_hi:+.3f}$] & "
                  f"{('$<$0.001' if t['p'] < 0.001 else '%.3f' % t['p'])} & "
                  f"{('$<$0.001' if t['p_holm'] < 0.001 else '%.3f' % t['p_holm'])} \\\\")
w('tab_ancestry.tex', "\n".join(alines))

# ------------------------------------------------- second-review extras: within-20%, subgroups
_x = extra['macro_f1']
_w = extra['within20']
facts['genocomplete_n'] = '{:,}'.format(_gc['genotype_complete_n']).replace(',', '{,}')
facts['genocomplete_joint'] = f"{_x['joint_complete']['mean']:.3f}"
facts['genocomplete_clin'] = f"{_x['joint_clinical_complete']['mean']:.3f}"
facts['genocomplete_drop'] = \
    f"{_x['joint_complete']['mean'] - _x['joint_clinical_complete']['mean']:.3f}"
facts['genocomplete_p'] = _pfmt(extra['tests']['joint_vs_joint_clinical_complete']['p'])
facts['norace_joint'] = f"{_x['joint_norace']['mean']:.3f}"
facts['norace_alone'] = f"{_x['alone_norace']['mean']:.3f}"
# printed as a magnitude: the sentence in Section 5.2 says which direction it goes
facts['norace_drop'] = f"{abs(_x['joint']['mean'] - _x['joint_norace']['mean']):.3f}"
facts['norace_p'] = _pfmt(extra['tests']['joint_vs_joint_norace']['p'])
for _k, _f in (('joint', 'withintwenty_joint'), ('alone', 'withintwenty_alone'),
               ('iwpc_pharmacogenetic', 'withintwenty_iwpcpg'),
               ('iwpc_clinical', 'withintwenty_iwpcclin'),
               ('oracle_class', 'withintwenty_oracle')):
    facts[_f] = "%.0f\\%%" % (100 * _w[_k]['mean'])
facts['withintwenty_ci'] = ("[%+.0f, %+.0f] points" % tuple(
    -100 * np.array(extra['tests']['joint_w20_vs_iwpc_w20']['ci95'])[::-1]))
facts['withintwenty_p'] = _pfmt(extra['tests']['joint_w20_vs_iwpc_w20']['p'])
facts['withintwenty_gap'] = "%.0f" % (100 * (_w['iwpc_pharmacogenetic']['mean'] - _w['joint']['mean']))
w('tab_w20.tex', "\n".join([
    f"Joint three-class model, class mapped to its training median dose & {facts['withintwenty_joint']} \\\\",
    f"One site alone, same mapping & {facts['withintwenty_alone']} \\\\",
    f"IWPC pharmacogenetic algorithm (continuous dose) & {facts['withintwenty_iwpcpg']} \\\\",
    f"IWPC clinical algorithm (continuous dose) & {facts['withintwenty_iwpcclin']} \\\\",
    f"Perfect class, same mapping (ceiling of a three-class output) & {facts['withintwenty_oracle']} \\\\"]))

# ------------------------------------------------- Table: cost, encrypted against secure aggregation
# ---------------------------------------------------------------- Table 2: encrypted fidelity and cost
lines = []
for name, d in he.items():
    arm = 'clear gradients' if d['z'] == 0 else f"DP, $z={d['z']:g}$"
    eps = '--' if d['z'] == 0 else f"{d['eps']:.2f}"
    h = d['heads'][0]
    dev = "$" + f"{d['worst_dev'] * 1e6:.1f}" + "\\times10^{-6}$"
    lines.append(f"{arm} & {d['seed']} & {d['T']} & {eps} & {d['enc']['macro_f1']:.4f} & "
                 f"{d['plain']['macro_f1']:.4f} & {100 * d['agreement_enc_vs_plain']:.0f}\\% & "
                 f"{dev} \\\\")
w('tab_enc.tex', "\n".join(lines))
d0 = he['enc_seed0_z0.json']; h0 = d0['heads'][0]
facts['enc_server_step_s'] = round(h0['sec_server_step'], 1)
facts['enc_weight_enc_s'] = round(h0['sec_weight_enc_step'], 1)
facts['enc_decrypt_s'] = round(h0['sec_decrypt_step'], 2)
facts['enc_upload_mb'] = round(h0['MB_weight_upload_step'])
facts['enc_data_once_s'] = round(d0['sec_data_encrypt_once'], 1)
wd = max(x['worst_dev'] for x in he.values())
facts['enc_worst_dev'] = '$%d\\times10^{-6}$' % round(wd * 1e6)
facts['enc_chunks'] = d0['chunks']
facts['n_train'] = '{:,}'.format(d0['N']).replace(',', '{,}')
facts['enc_agree'] = int(100 * min(x['agreement_enc_vs_plain'] for x in he.values()))

# ---------------------------------------------------------------- cost comparison table
_lg = sag['sec_local_gradient_max']
_up_enc_run = facts['enc_upload_mb'] * 100 * 2 / 1000.0        # GB over 100 steps, two heads
_t_enc_run = (facts['enc_server_step_s'] + facts['enc_weight_enc_s'] + facts['enc_decrypt_s']) * 100 * 2 / 60.0
# the one single-configuration measurement of the whole protocol: the end-to-end threshold run
_t_thr_run_h = 2 * thr['steps'] * float(np.mean(
    [h['sec_weight_enc_step'] + h['sec_server_step'] + h['sec_pack_step']
     + h['sec_joint_decrypt_step'] for h in thr['heads']])) / 3600.0
# traffic of the end-to-end threshold run, measured at ITS OWN configuration (OpenFHE, ring
# 2^15, 7 levels) rather than borrowed from the TenSEAL ring-2^14 figure, so that the bold row
# of this table is one configuration in both of its numbers, as its footnote claims.
_thr_ct_mb = trf['bytes_per_ciphertext_fresh'] / 1e6
_thr_up_step_mb = _thr_ct_mb                              # one packed weight ciphertext per step
# Phase 2 is per site: no site can place its rows in another site's ciphertext, so the
# one-off upload is P x (features + labels) ciphertexts, not one set. The end-to-end run
# encrypted the pooled rows and therefore measured one set; we scale it to the P-site layout
# the protocol of Fig. 1 specifies.
_thr_up_data_mb = _thr_ct_mb * (thr['d'] + 1) * thr['P']  # features + labels, once per site
_thr_up_run_mb = _thr_up_data_mb + _thr_up_step_mb * thr['steps'] * len(thr['heads'])
w('tab_cost.tex', "\n".join([
    f"Data upload, once & {facts['enc_data_once_s']}\\,s, {facts['enc_chunks']} ct/feature & none \\\\",
    f"Weight encryption, upload, per step & {facts['enc_weight_enc_s']}\\,s, {facts["enc_upload_mb"]}\\,MB & none \\\\",
    f"Gradient computation, per step & {facts['enc_server_step_s']}\\,s (server) & "
    f"{1e3 * _lg:.2f}\\,ms (site, clear) \\\\",
    f"Aggregation over sites, per step & included above & {1e3 * sag['sec_server_sum_per_step']:.2f}\\,ms \\\\",
    f"Noise shares, per step & not priced$^{{c}}$ & not priced$^{{c}}$ \\\\",
    f"Decryption, per step & {facts['enc_decrypt_s']}\\,s / "
    f"{np.mean([h['sec_joint_decrypt_step'] for h in thr['heads']]):.1f}\\,s$^{{d}}$ & none \\\\",
    f"Weight uplink, per step, one party & {facts['enc_upload_mb']}\\,MB & none \\\\",
    f"Gradient uplink, per site per step & none & {sag['bytes_up_per_site_step'] / 1000:.1f}\\,kB \\\\",
    f"Rows above, 100 steps, two heads$^{{a}}$ & {_up_enc_run:.0f}\\,GB, {_t_enc_run:.0f}\\,min & "
    f"{sag['mb_up_all_sites_run']:.1f}\\,MB, $<1$\\,s \\\\",
    f"\\textbf{{Whole run, end to end, {thr['P']} key shares}}$^{{b}}$ & "
    f"\\textbf{{{_t_thr_run_h:.1f}\\,h, {_thr_up_run_mb / 1000:.2f}\\,GB}} & "
    f"\\textbf{{{sag['mb_up_all_sites_run']:.1f}\\,MB, $<1$\\,s}} \\\\"]))
facts['enc_total_traffic'] = "%.0f\\,GB" % _up_enc_run
facts['enc_total_time'] = "%.0f minutes" % _t_enc_run
facts['secagg_traffic_run'] = "%.1f\\,MB" % sag['mb_up_all_sites_run']
facts['secagg_gradient_ms'] = "%.2f" % (1e3 * _lg)
facts['secagg_sum_ms'] = "%.2f" % (1e3 * sag['sec_server_sum_per_step'])
_ratio_traffic = facts['enc_upload_mb'] * 1e6 / sag['bytes_up_per_site_step']
facts['cost_ratio_traffic'] = "%d{,}000" % round(_ratio_traffic / 1000)
# ---- the two ratios the paper quotes, both on ONE basis: whole run against whole run, every
# party's traffic and every party's compute on each side. Quoting a per-party encrypted figure
# against a per-site plaintext figure is what made v11's ratios disagree with its own last row.
facts['thr_ct_mb'] = "%.1f" % _thr_ct_mb
facts['thr_up_run_gb'] = "%.2f" % (_thr_up_run_mb / 1000)
facts['thr_ring_pow'] = "2^{%d}" % int(round(np.log2(trf['ring_dim'])))
facts['thr_traffic_openfhe'] = trf['openfhe']
_secagg_run_s = (sum(v['sec_per_gradient'] for v in sag['per_site'].values())
                 + sag['sec_server_sum_per_step']) * sag['T'] * sag['heads']
facts['secagg_run_s'] = "%.2f" % _secagg_run_s
facts['cost_ratio_compute_run'] = "%d{,}000" % round(_t_thr_run_h * 3600 / _secagg_run_s / 1000)
facts['cost_ratio_traffic_run'] = "%d" % round(_thr_up_run_mb / sag['mb_up_all_sites_run'])
facts['thr_up_data_gb'] = "%.2f" % (_thr_up_data_mb / 1000)
facts['thr_up_steps_mb'] = "%.0f" % (_thr_up_step_mb * thr['steps'] * len(thr['heads']))
# The headline phrase is generated from the two ratios rather than typed, so it cannot drift
# away from the table again.
_ORDERS = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five'}


def _orders(x):
    # "nearly three" when the ratio rounds up to a power of ten it has not reached:
    # 913 is 10^2.96 and must not be quoted as three orders of magnitude.
    _e = np.log10(x)
    _k = int(round(_e))
    return ('nearly ' if _e < _k else '') + _ORDERS[_k]


_rc = _t_thr_run_h * 3600 / _secagg_run_s
_rt = _thr_up_run_mb / sag['mb_up_all_sites_run']
facts['cost_ratio'] = (f"{_orders(_rc)} orders of magnitude in compute and "
                       f"{_orders(_rt)} in traffic")

# ---------------------------------------------------------------- Table 3: model inversion
lines = []
for gene, label, k in (('VKORC1_-1639', 'VKORC1 $-1639$ (3 genotypes)', 'vk'),
                       ('CYP2C9', 'CYP2C9 diplotype (6 genotypes)', 'cy')):
    rs = [r for r in inv['runs'] if r['gene'] == gene]
    base = np.mean([r['baseline_marginal'] for r in rs])
    off = [r['protection_off']['accuracy'] for r in rs]
    bal = np.mean([r['protection_off']['balanced_accuracy'] for r in rs])
    cells = [f"{base:.3f}"]
    if ib:
        # the model-free adversary: same covariates, same dose class, no model (S4)
        _fr = [r['model_free']['accuracy'] for r in ib['runs'] if r['gene'] == gene]
        cells.append(f"{float(np.mean(_fr)):.3f}")
    cells += [ms(off), f"{bal:.3f}"]
    facts[f'inv_{k}_bal'] = round(float(bal), 3)
    _nm = [r['protection_off']['recall_non_modal'] for r in rs
           if r['protection_off']['recall_non_modal'] is not None]
    facts[f'inv_{k}_minor'] = round(float(np.mean(_nm)), 3) if _nm else '--'
    # The table carries the two levels the argument turns on: z=2 is the largest noise at which any
    # utility survives, z=8 the level at which inversion is back at the population baseline. The
    # higher levels are in Table S6 and say the same thing as z=8.
    for z in (2, 8):
        cells.append(f"{np.mean([r[f'protection_on_z{z}']['accuracy'] for r in rs]):.3f}")
    lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    facts[f'inv_{k}_base'] = round(float(base), 3)
    facts[f'inv_{k}_off'] = round(float(np.mean(off)), 3)
    facts[f'inv_{k}_zeight'] = round(float(np.mean([r['protection_on_z8']['accuracy'] for r in rs])), 3)
w('tab_inversion.tex', "\n".join(lines))
facts['inv_gain_points'] = round(100 * (facts['inv_vk_off'] - facts['inv_vk_base']), 1)
# the inversion attack is now run at every noise level of the utility curve, so the figure's
# claim can be read off at the one epsilon where utility is not yet destroyed
_vk = [r for r in inv['runs'] if r['gene'].startswith('VKORC1')]
for _z in (2, 4):
    _k = f'protection_on_z{_z}'
    if _k in _vk[0]:
        facts[f'inv_vk_z{"two" if _z == 2 else "four"}'] = \
            "%.3f" % float(np.mean([r[_k]['accuracy'] for r in _vk]))
facts['inv_n_targets'] = int(np.mean([r['n_targets'] for r in inv['runs'] if r['gene'].startswith('VKORC1')]))
facts['inv_seeds'] = len([r for r in inv['runs'] if r['gene'] == 'CYP2C9'])

# ------------------------------- the model-free baseline for the inversion attack (S4)
# The marginal baseline answers "what does an attacker who knows nothing know?", not "what does
# releasing the model cost?", because the inversion adversary also holds the covariates and the
# patient's own dose class. This block prices that adversary, and the best model-based one.
# Guarded by the presence of the result file, so the pipeline still runs without it.
if ib:
    _ibt = ib['tests']
    for gene, k in (('VKORC1_-1639', 'vk'), ('CYP2C9', 'cy')):
        rs = [r for r in ib['runs'] if r['gene'] == gene]
        acc = lambda kk: [r[kk]['accuracy'] for r in rs]
        for tag, nm in (('model_free', 'free'), ('inv_cond', 'cond'), ('inv_flat', 'flat')):
            facts[f'invb_{k}_{nm}'] = "%.3f" % float(np.mean(acc(tag)))
        facts[f'invb_{k}_free_bal'] = "%.3f" % float(np.mean(
            [r['model_free']['balanced_accuracy'] for r in rs]))
        facts[f'invb_{k}_free_ci'] = _ci_seeds(acc('model_free'))
        facts[f'invb_{k}_class_only'] = "%.3f" % float(np.mean(acc('class_only')))
        facts[f'invb_{k}_no_class'] = "%.3f" % float(np.mean(acc('logistic_noclass')))
        facts[f'invb_{k}_trees'] = "%.3f" % float(np.mean(acc('trees')))
        _t = _ibt[gene]['inv_cond_vs_model_free']
        facts[f'invb_{k}_cost'] = "%+.3f" % _t['mean_diff']
        facts[f'invb_{k}_cost_ci'] = "[$%+.3f$, $%+.3f$]" % tuple(_t['ci95'])
        facts[f'invb_{k}_cost_p'] = _pfmt(_t['p'])
    # the headline replacement for \finvgainpoints: what the released model adds over an
    # adversary who holds the same side information and no model
    facts['invb_vk_cost_points'] = "%.1f" % abs(
        100 * _ibt['VKORC1_-1639']['inv_cond_vs_model_free']['mean_diff'])
    facts['invb_vk_free_points'] = "%.1f" % (
        100 * _ibt['VKORC1_-1639']['model_free_vs_marginal']['mean_diff'])
    facts['invb_seeds'] = len([r for r in ib['runs'] if r['gene'] == 'CYP2C9'])
    facts['invb_chosen'] = 'multinomial logistic regression'
    # S4 table: the ladder of adversaries, both genes
    _rows = [('Guess the commonest genotype (the marginal)', 'marginal'),
             ('Covariates only, no model', 'logistic_noclass'),
             ('Covariates + own dose class, no model', 'model_free'),
             ('Inversion: marginal prior + released model', 'inv_flat'),
             ('Inversion: covariate prior + released model', 'inv_cond')]
    _lines = []
    for lab, tag in _rows:
        cells = []
        for gene in ('VKORC1_-1639', 'CYP2C9'):
            rs = [r for r in ib['runs'] if r['gene'] == gene]
            cells.append(ms([r[tag]['accuracy'] for r in rs]))
            cells.append("%.3f" % float(np.mean([r[tag]['balanced_accuracy'] for r in rs])))
        _lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    w('tab_invbaseline.tex', "\n".join(_lines))

# ---------------------------------------------------------------- Table 4: membership inference per site
sizes, own, pool_, z16 = {}, {}, {}, {}
for r in mi['runs']:
    for s, c in r['per_site'].items():
        sizes[s] = c['n_train']
        own.setdefault(s, []).append(c['site_model']['bal_acc'])
        pool_.setdefault(s, []).append(c['pooled_model']['bal_acc'])
        z16.setdefault(s, []).append(c['site_model_z16']['bal_acc'])
order = sorted(sizes, key=lambda s: sizes[s])
w('tab_mi.tex', "\n".join(
    f"{s} & {sizes[s]} & {np.mean(own[s]):.3f} & {np.mean(z16[s]):.3f} & {np.mean(pool_[s]):.3f} \\\\"
    for s in order))
_sel = [order[0], order[len(order) // 2], order[-1]]
w('tab_mi_short.tex', "\n".join(
    f"{s} & {sizes[s]} & {np.mean(own[s]):.3f} & {np.mean(z16[s]):.3f} & {np.mean(pool_[s]):.3f} \\\\"
    for s in _sel))
n = np.array([sizes[s] for s in order], float)
a = np.array([np.mean(own[s]) for s in order])
facts['mi_corr'] = round(float(np.corrcoef(n, a)[0, 1]), 2)
facts['mi_small'] = round(float(a[n < 150].mean()), 3)
facts['mi_large'] = round(float(a[n >= 150].mean()), 3)
# the attacker's best case for the defence: the largest site. It is the closest to chance, and
# it is NOT at chance -- the main text said "falls to chance" where S4 says it never reaches it
facts['mi_largest_own'] = round(float(a[-1]), 3)
facts['mi_min_own'] = round(float(a.min()), 3)
facts['mi_pooled'] = round(float(np.mean([r['pooled']['bal_acc'] for r in mi['runs']])), 3)
# the OTHER membership statistic: the same per-site attacker, run against the joint model.
# mi_pooled above is a different attacker (membership over all pooled training patients), and the
# two must never be quoted as one another.
_pj = np.array([np.mean(pool_[s]) for s in order])
_po = np.array([np.mean(own[s]) for s in order])
facts['mi_joint_persite'] = round(float(_pj.mean()), 3)
facts['mi_own_persite'] = round(float(_po.mean()), 3)
facts['mi_joint_worst'] = round(float(max(v for s in order for v in pool_[s])), 3)
facts['mi_joint_small'] = round(float(_pj[n < 150].mean()), 3)
facts['mi_advantage_own'] = round(float(_po.mean() - 0.5), 3)
facts['mi_advantage_joint'] = round(float(_pj.mean() - 0.5), 3)
facts['mi_cut'] = 150
facts['mi_seeds'] = len(mi['runs'])
_b, _a0 = np.polyfit(np.log10(n), a, 1)
_r = np.corrcoef(np.log10(n), a)[0, 1]
facts['mi_fit'] = ("$%.3f%+.3f\\log_{10} n$ ($r=%.2f$)" % (_a0, _b, _r))

# ---------------------------------------------------------------- Table 5: gradient reconstruction
by = {}
for r in grad['runs']:
    by.setdefault(r['site'], []).append(r)
lines = []
for s, rs in sorted(by.items(), key=lambda t: t[1][0]['Np']):
    cells = [f"{rs[0]['Np']}", f"{rs[0]['chance']:.3f}",
             f"{np.mean([r['plain_FL'] for r in rs]):.3f}",
             f"{np.mean([r['secagg_no_collusion'] for r in rs]):.3f}",
             f"{np.mean([r['ours_collusion_z8'] for r in rs]):.3f}"]
    lines.append(f"{s} & " + " & ".join(cells) + " \\\\")
w('tab_grad.tex', "\n".join(lines))
small = [r for r in grad['runs'] if r['Np'] < 100]
facts['grad_plain_min'] = '%d\\%%' % round(100 * min(r['plain_FL'] for r in grad['runs']))
facts['grad_plain_max'] = '%d\\%%' % round(100 * max(r['plain_FL'] for r in grad['runs']))
facts['grad_ours_max'] = round(float(max(r['ours_collusion_z8'] for r in grad['runs'])), 3)
facts['grad_chance_max'] = round(float(max(r['chance'] for r in grad['runs'])), 3)
facts['grad_secagg_max'] = round(float(max(r['secagg_no_collusion'] for r in grad['runs'])), 3)

# ---------------------------------------------------------------- Table 6: privacy-accuracy curve
R = cur['runs']
zs = [2, 4, 8, 12, 16, 24, 32, 48, 64]
w('tab_curve.tex', "\n".join(
    f"{z:g} & {R[0][f'z{z:g}']['eps']:.2f} & " +
    ms([r[f'z{z:g}']['macro_f1'] for r in R]) + " \\\\" for z in zs))
# The curve's own single-site reference averages the 21 per-site macro-F1 values, while
# Table 1 computes macro-F1 over all held-out patients at once; the two differ by construction,
# so the paper uses the Table 1 definition everywhere and reports the other here under its own
# name, rather than quoting two 'one site alone' numbers.
facts['curve_alone_persite'] = round(float(np.mean([r['alone_mean'] for r in R])), 3)
facts['curve_alone'] = facts['fi_alone']
facts['curve_joint'] = round(float(np.mean([r['joint_clear'] for r in R])), 3)
facts['curve_noise_only'] = round(float(np.mean([r['noise_only_z32'] for r in R])), 3)
facts['curve_ztwo_eps'] = round(R[0]['z2']['eps'], 1)
facts['curve_ztwo_fi'] = round(float(np.mean([r['z2']['macro_f1'] for r in R])), 3)
facts['curve_zfour_fi'] = round(float(np.mean([r['z4']['macro_f1'] for r in R])), 3)
facts['curve_seeds'] = len(R)
# The DP experiments draw noise at sd*sqrt(P) (common_warf.py), the conservative convention in
# which the honest party's own share must carry the whole variance under P-1 collusion. If every
# site follows the protocol the released gradient carries P*sigma^2, which is the same guarantee at
# a smaller epsilon: accounting the realised noise gives z_eff = z*sqrt(P). Both are printed, so
# the privacy-accuracy figure cannot be read as if the collusion convention were the only one.
_P_INST = 21


def _eps_total(z, T=cur['meta']['T_dp'], delta=1e-5, heads=2):
    rho = heads * T / (2.0 * z * z)
    return float(rho + 2 * np.sqrt(rho * np.log(1 / delta)))


facts['curve_ztwo_eps_honest'] = round(_eps_total(2.0 * np.sqrt(_P_INST)), 1)
facts['curve_zeight_eps'] = round(_eps_total(8.0), 1)
facts['curve_zeight_eps_honest'] = round(_eps_total(8.0 * np.sqrt(_P_INST)), 1)
facts['curve_eps_check'] = round(_eps_total(2.0), 1)        # must equal curve_ztwo_eps
assert abs(facts['curve_eps_check'] - facts['curve_ztwo_eps']) < 0.2, 'epsilon accounting drift'
facts['dp_noise_factor'] = "%.1f" % np.sqrt(_P_INST)


# ---------------------------------------------------------------- S: per-site table
# Built from clinical.json, the same 20-seed run as every per-site fact in the paper. It was
# built from the 5-seed pilot through v12, which made the supplement disagree with the main
# text on the sign of the gain/size correlation and on the win/loss count.
P_, L_, A_ = (C['joint']['per_site_mean'], C['alone']['per_site_mean'],
              C['avgloc']['per_site_mean'])
rows_ps = sorted(((int(build['site_sizes'][s]), s) for s in P_ if P_[s] is not None and L_[s] is not None))
w('tab_persite.tex', "\n".join(
    f"{s} & {n} & {L_[s]:.3f} & {A_[s]:.3f} & {P_[s]:.3f} & {P_[s] - L_[s]:+.3f} \\\\" for n, s in rows_ps))
# the per-site sentences of S2, generated rather than typed
_PS_CUT = 200
_ps_pairs = [(n, P_[s] - L_[s], s) for n, s in rows_ps]
facts['persite_cut'] = _PS_CUT
facts['persite_gain_small'] = "%+.3f" % np.mean([g for n, g, _ in _ps_pairs if n < _PS_CUT])
facts['persite_gain_large'] = "%+.3f" % np.mean([g for n, g, _ in _ps_pairs if n >= _PS_CUT])
_ps_worst = sorted(_ps_pairs, key=lambda t: t[1])[:2]
for _i, _tag in enumerate(('worst', 'secondworst')):
    facts[f'persite_{_tag}_gain'] = "%+.3f" % _ps_worst[_i][1]
    facts[f'persite_{_tag}_site'] = _ps_worst[_i][2]
    facts[f'persite_{_tag}_n'] = _ps_worst[_i][0]
facts['persite_min_n'] = min(n for n, _, _ in _ps_pairs)
facts['persite_max_n'] = max(n for n, _, _ in _ps_pairs)

# ---------------------------------------------------------------- S: DP utility beside inversion accuracy
rs_vk = [r for r in inv['runs'] if r['gene'].startswith('VKORC1')]
# every noise level the inversion attack was actually run at, read off the stored run rather
# than typed, so the table cannot fall behind the attack
_inv_zs = sorted(int(k.split('_z')[1]) for k in rs_vk[0] if k.startswith('protection_on_z'))
w('tab_inv_cost.tex', "\n".join(
    f"{z} & {rs_vk[0][f'protection_on_z{z}']['eps']:.2f} & "
    f"{np.mean([r[f'protection_on_z{z}']['accuracy'] for r in rs_vk]):.3f} & "
    f"{np.mean([r[f'protection_on_z{z}']['utility'] for r in rs_vk]):.3f} \\\\" for z in _inv_zs))
facts['inv_levels'] = len(_inv_zs)
facts['curve_levels'] = len(cur['meta']['zs'])
facts['inv_eps_max'] = "%.1f" % rs_vk[0][f'protection_on_z{min(_inv_zs)}']['eps']
facts['inv_eps_min'] = "%.1f" % rs_vk[0][f'protection_on_z{max(_inv_zs)}']['eps']
facts['curve_eps_min'] = "%.2f" % _eps_total(float(max(cur['meta']['zs'])))

# ------------------------------- the two macro-F1 definitions, kept apart on purpose
# Table 1 pools every held-out patient and takes macro-F1 once; the per-site table averages the
# 21 site-level macro-F1 values. Both are reported, each labelled, and neither is quoted as the
# other (this is the inconsistency the first review raised, now stated rather than hidden).
for key, arm in (('fi_alone_persite', 'alone'), ('fi_joint_persite', 'joint'),
                 ('fi_avgloc_persite', 'avgloc'), ('fi_fedavg_persite', 'fedavg_E1')):
    _ps = [v for v in C[arm]['per_site_mean'].values() if v is not None]
    facts[key] = f"{np.mean(_ps):.3f}"
_gain_ps = [C['joint']['per_site_mean'][s_] - C['alone']['per_site_mean'][s_]
            for s_ in C['joint']['per_site_mean']
            if C['joint']['per_site_mean'][s_] is not None and C['alone']['per_site_mean'][s_] is not None]
facts['gain_persite'] = f"{np.mean(_gain_ps):+.3f}"
facts['n_test'] = int(np.mean([sum(r[str(k)]['n'] for k in (0, 1, 2)) for r in clin['per_class_joint']]))
facts['fi_hgb'] = f"{ceil['arms']['hgb']['mean']:.3f}"
facts['fi_hgb_tuned'] = f"{ceil['arms']['hgb_tuned']['mean']:.3f}"
facts['fi_rf'] = f"{ceil['arms']['rf']['mean']:.3f}"

# ------------------------------- grid-searched tree ceiling and the target-INR ablation
_t = tuned['arms']
_tt = tuned['tests']
facts['fi_hgb_grid'] = f"{_t['hgb_grid_thresholded']['mean']:.3f}"
facts['fi_hgb_grid_sd'] = f"{_t['hgb_grid_thresholded']['sd']:.3f}"
facts['fi_hgb_grid_plain'] = f"{_t['hgb_grid_argmax']['mean']:.3f}"
facts['hgb_grid_size'] = tuned['grid_size']
facts['hgb_grid_gap'] = f"{_tt['joint_vs_hgb_grid_thresholded']['mean_diff']:.3f}"
facts['hgb_grid_ci'] = ("[$%+.3f$, $%+.3f$]" %
                        tuple(_tt['joint_vs_hgb_grid_thresholded']['ci95']))
facts['hgb_grid_p'] = _pfmt(_tt['joint_vs_hgb_grid_thresholded']['p'])
facts['fi_no_inr'] = f"{_t['joint_no_inr']['mean']:.3f}"
facts['fi_no_inr_alone'] = f"{_t['alone_no_inr']['mean']:.3f}"
facts['no_inr_p'] = _pfmt(_tt['joint_vs_joint_no_inr']['p'])
facts['no_inr_diff'] = f"{-_tt['joint_vs_joint_no_inr']['mean_diff']:+.3f}"
w('tab_ceiling.tex', "\n".join([
    f"Gradient boosting, defaults, argmax & {facts['fi_hgb']} \\\\",
    f"Gradient boosting, defaults, two-threshold rule & {facts['fi_hgb_tuned']} \\\\",
    f"Gradient boosting, {facts['hgb_grid_size']}-point grid, argmax & "
    f"{facts['fi_hgb_grid_plain']} \\\\",
    f"Gradient boosting, {facts['hgb_grid_size']}-point grid, two-threshold rule & "
    f"{facts['fi_hgb_grid']} \\\\",
    f"Random forest, 400 trees & {facts['fi_rf']} \\\\",
    f"\\textbf{{Joint polynomial network (encryptable)}} & \\textbf{{{facts['fi_pooled']}}} \\\\"]))

# ------------------------------- equivalence test for the federated-averaging arm
from scipy import stats as _st  # noqa: E402
_d = np.array(clin['arms']['joint']['per_seed']) - np.array(clin['arms']['fedavg_E1']['per_seed'])
_margin = 0.006                         # a tenth of the pooling gain, fixed before the test
_se = _st.sem(_d)
_tost = max(_st.t.sf((_d.mean() + _margin) / _se, len(_d) - 1),
            _st.t.cdf((_d.mean() - _margin) / _se, len(_d) - 1))
facts['tost_margin'] = f"{_margin:.3f}"
facts['tost_p'] = _pfmt(_tost)

# ------------------------------- what the ciphertext layout costs
facts['pack_mb_unpacked'] = "%.0f" % pak['mb_upload_unpacked_step']
facts['pack_mb_packed'] = "%.1f" % pak['mb_upload_packed_step']
facts['pack_entries'] = pak['n_weight_entries']
facts['pack_extract_step_s'] = "%.0f" % pak['sec_extract_per_step']
facts['pack_server_step_packed_s'] = "%.0f" % (pak['sec_extract_per_step'] + facts['enc_server_step_s'])
_ratio_traffic_packed = pak['mb_upload_packed_step'] * 1e6 / sag['bytes_up_per_site_step']
facts['cost_ratio_traffic_packed'] = "%d" % round(_ratio_traffic_packed)
facts['pack_ct_mb'] = "%.1f" % (pak['bytes_per_ciphertext'] / 1e6)
facts['pack_upload_factor'] = "%d" % round(pak['upload_reduction_factor'])
facts['pack_server_packed'] = facts['pack_server_step_packed_s']
facts['secagg_kb'] = "%.1f" % (sag['bytes_up_per_site_step'] / 1000)

# ------------------------------- threshold protocol run end to end with real P-party keys
_hh = thr['heads']
_n_entries = thr['d'] * 4 + 4                 # gradient ciphertexts decrypted per step per head
facts['thr_parties'] = thr['P']
facts['thr_steps'] = thr['steps']
facts['thr_ring'] = thr['ring_dim']
facts['thr_heads_done'] = len(_hh)
facts['thr_worst_dev'] = "$%.1f\\times10^{-9}$" % (1e9 * max(h['worst_dev'] for h in _hh))
facts['thr_keygen_s'] = round(sum(thr['phase0_keygen'].values()), 1)
facts['thr_upload_s'] = round(thr['phase2_data_upload_s'], 1)
facts['thr_weight_enc_s'] = round(float(np.mean([h['sec_weight_enc_step'] for h in _hh])), 1)
facts['thr_server_s'] = round(float(np.mean([h['sec_server_step'] for h in _hh])), 1)
facts['thr_levels'] = thr['levels']
facts['thr_steps_total'] = thr['steps'] * len(_hh)      # both heads
facts['thr_pack_s'] = round(float(np.mean([h['sec_pack_step'] for h in _hh])), 1)
facts['thr_decrypt_step_s'] = round(float(np.mean([h['sec_joint_decrypt_step'] for h in _hh])), 1)
# the 5-step run decrypted every gradient entry separately: that run is where the per-ciphertext
# cost and the entry-wise per-step cost come from
_hh5 = thr5['heads']
_dec5 = float(np.mean([h['sec_joint_decrypt_step'] for h in _hh5]))
facts['thr_decrypt_entrywise_step_s'] = round(_dec5, 1)
facts['thr_decrypt_per_ct_s'] = round(_dec5 / _n_entries, 2)
facts['thr_entries'] = _n_entries
facts['thr_short_steps'] = thr5['steps']
facts['thr_short_worst_dev'] = "$%.1f\\times10^{-9}$" % (1e9 * max(h['worst_dev'] for h in _hh5))
facts['thr_run_hours'] = "%.1f" % _t_thr_run_h
# The per-step deviation range over both heads. The text used to assert "between 1e-10 and
# 1e-9", which its own quoted maximum (6.3e-9) contradicts; both endpoints are now generated.
_dev_all = [x for h in _hh for x in h['dev_per_step']]
facts['thr_dev_min'] = "$%.1f\\times10^{-10}$" % (1e10 * min(_dev_all))
facts['thr_dev_max'] = "$%.1f\\times10^{-9}$" % (1e9 * max(_dev_all))
# Which step the high head peaks at, 1-based, so the supplement need not say "index 22".
_hi = max(_hh, key=lambda h: max(h['dev_per_step']))
facts['thr_dev_peak_step'] = _hi['dev_per_step'].index(max(_hi['dev_per_step'])) + 1
w('tab_threshold.tex', "\n".join([
    f"(0) Collective key generation, once & {facts['thr_keygen_s']}\\,s \\\\",
    f"(2) Encrypted data upload, once & {facts['thr_upload_s']}\\,s \\\\",
    f"(3a) Weight encryption, per step & {facts['thr_weight_enc_s']}\\,s \\\\",
    f"(3b) Server circuit and sum over sites, per step & {facts['thr_server_s']}\\,s \\\\",
    f"(3c) Packing {facts['thr_entries']} gradient entries into one ciphertext, per step & "
    f"{facts['thr_pack_s']}\\,s \\\\",
    f"(3d) Joint decryption of the packed ciphertext, per step & "
    f"{facts['thr_decrypt_step_s']}\\,s \\\\",
    f"(3d) Joint decryption entry by entry instead ({facts['thr_entries']} ct) & "
    f"{facts['thr_decrypt_entrywise_step_s']}\\,s \\\\"]))

# ------------------------------- Holm-Bonferroni correction over the main-text family
# Every superiority test quoted in the Results and Discussion sections is corrected together.
# The equivalence test for fedavg_E1 is a TOST and is not part of this family; it is reported
# with its own margin. Uncorrected p-values stay in the supplement.
_family = [('p_joint_alone', clin['tests']['joint_vs_alone']['p']),
           ('p_joint_avg', clin['tests']['joint_vs_avgloc']['p']),
           ('p_joint_fedavg_twenty', clin['tests']['joint_vs_fedavg_E20']['p']),
           ('p_geno', clin['tests']['joint_vs_joint_clinical_only']['p']),
           ('p_iwpc', clin['tests']['joint_vs_iwpc_pharmacogenetic']['p']),
           ('hgb_grid_p', tuned['tests']['joint_vs_hgb_grid_thresholded']['p']),
           ('no_inr_p', tuned['tests']['joint_vs_joint_no_inr']['p']),
           ('geno_complete_p', extra['tests']['joint_vs_joint_clinical_complete']['p']),
           ('no_race_p', extra['tests']['joint_vs_joint_norace']['p']),
           ('within_twenty_p', extra['tests']['joint_w20_vs_iwpc_w20']['p'])]
_m = len(_family)
_adj, _run = {}, 0.0
for _i, (_k, _p) in enumerate(sorted(_family, key=lambda kv: kv[1])):
    _run = max(_run, min(1.0, (_m - _i) * _p))          # Holm is monotone in the sorted order
    _adj[_k] = _run
for _k, _v in _adj.items():
    facts[_k + '_holm'] = _pfmt(_v)
facts['n_tests_family'] = _m
facts['holm_survivors'] = sum(1 for _v in _adj.values() if _v < 0.05)
_labels = {
    'p_joint_alone': 'Joint vs.\\ a site alone',
    'p_joint_avg': 'Joint vs.\\ the one-shot average of local models',
    'p_joint_fedavg_twenty': 'Joint vs.\\ federated averaging at $E=20$',
    'p_geno': 'Joint vs.\\ joint without genotype',
    'p_iwpc': 'Joint vs.\\ the published IWPC pharmacogenetic algorithm',
    'hgb_grid_p': 'Joint vs.\\ grid-searched boosted trees',
    'no_inr_p': 'Joint vs.\\ joint without target INR',
    'geno_complete_p': 'Genotype ablation, genotype-complete patients',
    'no_race_p': 'Joint vs.\\ joint without the race indicators',
    'within_twenty_p': 'Within 20\\% of dose: joint vs.\\ IWPC pharmacogenetic',
}
_raw = dict(_family)
w('tab_pvalues.tex', "\n".join(
    f"{_labels[_k]} & {('%.3f' % _raw[_k]) if _raw[_k] >= 0.001 else '$<$0.001'} & "
    f"{('%.3f' % _adj[_k]) if _adj[_k] >= 0.001 else '$<$0.001'} \\\\"
    for _k in sorted(_raw, key=lambda kk: _raw[kk])))

# ------------------------------------------- confirmatory run on a block of unscored seeds (S2)
# Optional: results/clinical_fresh.json, produced by
#   python3 -I code/exp_clinical_warf.py results/warfarin_clean.npz results/clinical_fresh.json 20 20
# i.e. seeds 20-39, splits and thresholds redrawn, no arm or hyper-parameter touched. If the file
# is absent the macros are not emitted and the supplement paragraph that uses them is not built.
_fp = os.path.join(W, 'results/clinical_fresh.json')
if os.path.exists(_fp):
    _fr = J('results/clinical_fresh.json')
    _FA = _fr['arms']
    facts['confirm_seedlo'] = _fr.get('seed_block', [_fr.get('seed0', 20)])[0]
    facts['confirm_seedhi'] = _fr.get('seed_block', [0, _fr.get('seed0', 20) + _fr['seeds'] - 1])[-1]
    facts['confirm_nseeds'] = _fr['seeds']
    for _a, _n in (('alone', 'alone'), ('joint', 'joint'), ('avgloc', 'avgloc'),
                   ('fedavg_E1', 'fedavgone'), ('fedavg_E20', 'fedavgtwenty'),
                   ('logreg', 'logreg')):
        facts['confirm_' + _n] = f"{_FA[_a]['mean']:.3f}"
    _ct = _fr['tests']['joint_vs_alone']
    facts['confirm_gain'] = f"{_ct['mean_diff']:+.3f}"
    facts['confirm_gain_ci'] = f"[${_ct['ci95'][0]:+.3f}$, ${_ct['ci95'][1]:+.3f}$]"
    facts['confirm_gain_p'] = ("<0.001" if _ct['p'] < 0.001 else f"={_ct['p']:.3f}")
    _cj = np.asarray(_fr['ancestry']['joint']['race_asian']['per_seed'], float)
    _cl = np.asarray(_fr['ancestry']['alone']['race_asian']['per_seed'], float)
    _cd = _cj - _cl
    _cci = _anc_st.t.interval(0.95, len(_cd) - 1, loc=_cd.mean(), scale=_anc_st.sem(_cd))
    facts['confirm_anc_asian_gain'] = f"{_cd.mean():+.3f}"
    facts['confirm_anc_asian_ci'] = f"[${_cci[0]:+.3f}$, ${_cci[1]:+.3f}$]"

# ------------------------------------------- repeatability of the cost ratio (S5, Section 5.4)
# Optional: results/timing_repeats/, three repeats of BOTH sides of the ratio on a second
# machine of the same shape as the one the paper's timings come from (see that directory's
# README.txt). The encrypted repeats are 3 steps, which is what the per-step phase costs the
# whole-run figure extrapolates from; the plaintext script averages 200 reps per site itself.
# Absent the directory, no macro is emitted and the paragraph that uses them is not built.
_RP = os.path.join(W, 'results/timing_repeats')
_rhe = sorted(glob.glob(os.path.join(_RP, 'e2e_*_rep*.json')))
_rsa = sorted(glob.glob(os.path.join(_RP, 'secagg_cost_rep*.json')))
if _rhe and _rsa:
    def _perstep(_d):
        # the same four phases the whole-run figure above is built from, averaged over heads
        return float(np.mean([_h['sec_weight_enc_step'] + _h['sec_server_step'] + _h['sec_pack_step']
                              + _h['sec_joint_decrypt_step'] for _h in _d['heads']]))

    def _sagrun(_d):
        return ((sum(_v['sec_per_gradient'] for _v in _d['per_site'].values())
                 + _d['sec_server_sum_per_step']) * _d['T'] * _d['heads'])

    _hd = [json.load(open(_f)) for _f in _rhe]
    _sd = [json.load(open(_f)) for _f in _rsa]
    for _d in _hd:   # a repeat at another configuration would not be a repeat
        assert _d['packed'] and _d['P'] == thr['P'] and _d['levels'] == thr['levels'] \
            and _d['ring_dim'] == thr['ring_dim'], _d
    _hs, _ss = [_perstep(_d) for _d in _hd], [_sagrun(_d) for _d in _sd]
    _hr = [200 * _x / 3600.0 for _x in _hs]          # 100 steps, two heads, as above
    _rr = sorted(200 * _p / _s for _p, _s in zip(_hs, _ss))
    facts['repeat_runs'] = len(_hs)
    facts['repeat_step_ref'] = "%.1f" % _perstep(thr)
    facts['repeat_step_lo'] = "%.1f" % min(_hs)
    facts['repeat_step_hi'] = "%.1f" % max(_hs)
    facts['repeat_run_lo'] = "%.2f" % min(_hr)
    facts['repeat_run_hi'] = "%.2f" % max(_hr)
    facts['repeat_step_cv'] = "%.0f" % (100 * np.std(_hs, ddof=1) / np.mean(_hs))
    facts['repeat_secagg_cv'] = "%.0f" % (100 * np.std(_ss, ddof=1) / np.mean(_ss))
    facts['repeat_secagg_ref'] = "%.3f" % _secagg_run_s
    facts['repeat_secagg_lo'] = "%.3f" % min(_ss)
    facts['repeat_secagg_hi'] = "%.3f" % max(_ss)
    # the ratio recomputed inside the second machine, both sides of it measured there
    facts['repeat_ratio_lo'] = "{:,}".format(int(round(_rr[0], -3))).replace(',', '{,}')
    facts['repeat_ratio_hi'] = "{:,}".format(int(round(_rr[-1], -3))).replace(',', '{,}')
    facts['repeat_ratio_order'] = _orders(float(np.mean(_rr)))
    facts['repeat_dev'] = '$%d\\times10^{-9}$' % round(max(_d['worst_dev'] for _d in _hd) * 1e9)
    w('tab_repeat.tex', "\n".join([
        f"Encrypted, per step per head & {facts['repeat_step_ref']}\\,s & "
        f"{facts['repeat_step_lo']}--{facts['repeat_step_hi']}\\,s & {facts['repeat_step_cv']}\\% \\\\",
        f"Encrypted, whole run$^{{a}}$ & {_t_thr_run_h:.2f}\\,h & "
        f"{facts['repeat_run_lo']}--{facts['repeat_run_hi']}\\,h & {facts['repeat_step_cv']}\\% \\\\",
        f"Secure aggregation, whole run$^{{a}}$ & {facts['repeat_secagg_ref']}\\,s & "
        f"{facts['repeat_secagg_lo']}--{facts['repeat_secagg_hi']}\\,s & {facts['repeat_secagg_cv']}\\% \\\\",
        f"Compute ratio & ${facts['cost_ratio_compute_run']}\\times$ & "
        f"${facts['repeat_ratio_lo']}$--${facts['repeat_ratio_hi']}\\times$ & --- \\\\"]))

# ---------------------------------------------------------------- facts as LaTeX macros
with open(os.path.join(OUT, 'facts.tex'), 'w') as f:
    for k, v in facts.items():
        name = k.replace('_', '')
        assert not any(c.isdigit() for c in name), name
        f.write(f"\\newcommand{{\\f{name}}}{{{v}}}\n")
json.dump(facts, open(os.path.join(OUT, 'facts.json'), 'w'), indent=1)
print(json.dumps(facts, indent=1))
