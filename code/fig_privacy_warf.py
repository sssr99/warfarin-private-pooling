"""The privacy-accuracy figure: utility and genotype-inversion accuracy against epsilon.

usage: python3 -I fig_privacy_warf.py <results_dir> <out.pdf>

Left axis: joint-model macro-F1 at each noise level, with the no-noise joint model, the
single-site arm and the noise-only control as reference lines. Right axis: VKORC1 inversion
accuracy at the same levels, with the population marginal as its reference. Both are read from
the stored result files; nothing is typed in.
"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# TrueType, not Type 3: OUP production rejects Type 3 faces, and the serif family matches the
# paper's body text instead of shipping two sans families into one page
matplotlib.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
})


def main(res_dir, out_pdf):
    cur = json.load(open(os.path.join(res_dir, 'attacks', 'curve.json')))
    inv = json.load(open(os.path.join(res_dir, 'attacks', 'inversion.json')))
    cl = json.load(open(os.path.join(res_dir, 'clinical.json')))
    R = cur['runs']
    zs = [z for z in cur['meta']['zs']]
    eps = [R[0][f'z{z:g}']['eps'] for z in zs]
    f1 = [float(np.mean([r[f'z{z:g}']['macro_f1'] for r in R])) for z in zs]
    sd = [float(np.std([r[f'z{z:g}']['macro_f1'] for r in R])) for z in zs]
    vk = [r for r in inv['runs'] if r['gene'].startswith('VKORC1')]
    inv_eps, inv_acc = [], []
    # every noise level the inversion attack was run at, so the red curve spans the same
    # epsilon range as the blue one instead of a third of it
    _zs = sorted(float(k[len('protection_on_z'):]) for k in vk[0]
                 if k.startswith('protection_on_z'))
    for z in _zs:
        k = f'protection_on_z{z:g}'
        inv_eps.append(float(np.mean([r[k]['eps'] for r in vk])))
        inv_acc.append(float(np.mean([r[k]['accuracy'] for r in vk])))
    inv_off = float(np.mean([r['protection_off']['accuracy'] for r in vk]))
    inv_base = float(np.mean([r['baseline_marginal'] for r in vk]))

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.errorbar(eps, f1, yerr=sd, marker='o', ms=3.2, lw=1.2, color='#1f4e79',
                capsize=2, label='macro-F1 (left)')
    ax.axhline(float(np.mean([r['joint_clear'] for r in R])), ls='--', lw=0.9, color='#1f4e79',
               label='joint, no noise')
    ax.axhline(cl['arms']['alone']['mean'], ls=':', lw=0.9, color='black', label='one site alone')
    ax.axhline(float(np.mean([r['noise_only_z32'] for r in R])), ls='-.', lw=0.9, color='grey',
               label='noise-only control')
    ax.set_xscale('log')
    ax.set_xlabel(r'$\varepsilon$ at $\delta=10^{-5}$ (lower is more private)')
    ax.set_ylabel('macro-F1, held-out', color='#1f4e79')
    ax.set_ylim(0.33, 0.66)
    ax2 = ax.twinx()
    ax2.plot(inv_eps, inv_acc, marker='s', ms=3.2, lw=1.2, color='#b03a2e',
             label='inversion (right)')
    ax2.axhline(inv_off, ls='--', lw=0.9, color='#b03a2e', label='inversion, no noise')
    ax2.axhline(inv_base, ls=':', lw=0.9, color='#b03a2e', label='population marginal')
    ax2.set_ylabel(r'$\it{VKORC1}$ recovery, top-1 of 3', color='#b03a2e')
    ax2.tick_params(axis='y', colors='#b03a2e')
    ax2.set_ylim(0.30, 0.60)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='center left', fontsize=5.4, frameon=True, framealpha=0.95,
              edgecolor='none', handlelength=1.8, labelspacing=0.28, borderpad=0.4)
    for s in ('top',):
        ax.spines[s].set_visible(False); ax2.spines[s].set_visible(False)
    fig.tight_layout(pad=0.4)
    fig.savefig(out_pdf)
    print('wrote', out_pdf, 'eps range', round(min(eps), 2), round(max(eps), 1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
