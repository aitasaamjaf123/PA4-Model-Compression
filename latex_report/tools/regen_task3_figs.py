"""Regenerates ONLY the three Task-3 figures that have presentation defects, writing them under the final report filenames.

  fig_t3_curves.pdf        (Fig. 1)  off-policy seed 6305 was hidden under seed 6304 (loss curves correlate r=0.9986) and raw per-update loss is very noisy
  fig_t3_roundtime.pdf     (Fig. 3)  colours differed between panels (a)/(b) and the legend covered the bars
  fig_t3_expected_app.pdf  (Fig. A2) axes wasted 60% of the area and the marker (draft) legend was missing

    python tools/regen_task3_figs.py --raw <path>/results/task3/raw --out results/task3

All other figures (fig_t3_align, fig_t3_isolated_app, fig_t3_amortization_app) are used exactly as produced on Kaggle.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DRAFTS = ['original', 'off_6304', 'off_6305', 'on_6304', 'on_6305']
SHORT = {'original': 'Orig.', 'off_6304': 'Off\n6304', 'off_6305': 'Off\n6305', 'on_6304': 'On\n6304', 'on_6305': 'On\n6305'}
PARTS = [('t_draft', 'draft proposals'), ('t_verify', 'target verification'), ('t_accept', 'accept / residual / bonus'), ('t_rollback', 'KV rollback / advance')]
COL = {'prefill': '#7f7f7f', 't_draft': '#1f77b4', 't_verify': '#ff7f0e', 't_accept': '#2ca02c', 't_rollback': '#d62728', 'host': '#9467bd'}


def smooth(y, w=10):
    y = np.asarray(y, float); return np.convolve(np.pad(y, (w // 2, w - 1 - w // 2), mode='edge'), np.ones(w) / w, mode='valid')


# ----------------------------------------------------------------------------- data preparation (no drawing)
def prep_curves(raw):
    return {k: pd.read_csv(Path(raw) / 'distill' / f'{k}_updates.csv') for k in ['off_6304', 'off_6305', 'on_6304', 'on_6305']}


def prep_roundtime(raw):
    d = pd.read_csv(Path(raw) / 'decomp.csv'); out = {}
    for g in [2, 4]:
        for n in DRAFTS:
            x = d[(d.gamma == g) & (d.draft == n)]; rr = x.rounds.sum(); parts = {k: x[k].sum() for k, _ in PARTS}
            out[(g, n)] = dict(per_round_ms={k: 1e3 * v / rr for k, v in parts.items()}, per_req_s={'prefill': x.t_prefill.mean(), **{k: v / len(x) for k, v in parts.items()},
                                                                                            'host': (x.time.sum() - x.t_prefill.sum() - sum(parts.values())) / len(x)})
    return out


def prep_expected(raw):
    raw = Path(raw); p = pd.read_csv(raw / 'prefix_rows.csv.gz'); s = pd.read_csv(raw / 'spec_runs.csv'); w = pd.read_csv(raw / 'workload.csv')
    p = p[p.bank.isin(['teacher', 'exact_spec_original_gamma4']) & (p.position <= 64)]
    e = p.groupby(['draft', 'prompt_id', 'domain3']).exp_acc.mean().rename('expected').reset_index()
    s4 = s[s.gamma == 4].groupby(['draft', 'prompt_id']).agg(a=('accepted', 'sum'), x=('examined', 'sum')).reset_index(); s4['empirical'] = s4.a / s4.x
    per_prompt = e.merge(s4, on=['draft', 'prompt_id'])
    r = p.groupby(['draft', 'domain3']).exp_acc.mean().rename('expected').reset_index(); w = w[(w.by == 'domain') & (w.group != 'all')].rename(columns={'group': 'domain3'})
    per_cell = r.merge(w[['draft', 'domain3', 'gamma', 'acc_per_examined']], on=['draft', 'domain3'])
    return per_prompt, per_cell


# ----------------------------------------------------------------------------- figures
def fig_curves(raw, out):
    U = prep_curves(raw); col = {'off': 'tab:blue', 'on': 'tab:red'}; fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
    for k, u in U.items():
        m, s = k.split('_'); seed2 = s == '6305'; x = u.tokens.values
        ax[0].plot(x, u.loss.values, color=col[m], alpha=.12, lw=.6)
        ax[0].plot(x, smooth(u.loss.values), color=col[m], lw=3.4 if seed2 else 1.5, alpha=.45 if seed2 else 1.0, label=f'{"Off" if m == "off" else "On"}-policy ({s})')
    ax[0].set_title('(a) forward-KL loss (faint: per update; bold: 10-update mean)'); ax[0].set_ylabel(r'mean $D_{KL}(p_T\|q)$ per token [nats]')
    grid = np.arange(256, 40001, 256)
    for s, ls in (('6304', '-'), ('6305', '--')):
        f = {m: np.interp(grid, U[f'{m}_{s}'].tokens.values, smooth(U[f'{m}_{s}'].loss.values)) for m in ('off', 'on')}
        ax[1].plot(grid, f['on'] - f['off'], ls, color='k', lw=1.4, label=f'seed {s}')
    ax[1].axhline(0, color='gray', lw=.8); ax[1].set_title('(b) on-policy minus off-policy loss (same seed, smoothed)'); ax[1].set_ylabel('loss difference [nats]')
    for a in ax: a.set_xlabel('teacher-scored response tokens'); a.grid(alpha=.3)
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8); fig.tight_layout(); fig.savefig(Path(out) / 'fig_t3_curves.pdf'); plt.close(fig)


def fig_roundtime(raw, out):
    R = prep_roundtime(raw); fig, ax = plt.subplots(1, 2, figsize=(11, 4.0)); xs, labels, k = [], [], 0
    for g in [2, 4]:
        for n in DRAFTS: xs.append(k); labels.append(SHORT[n]); k += 1
        k += 1
    keys = [(g, n) for g in [2, 4] for n in DRAFTS]
    for a, (field, order, ylabel) in zip(ax, [('per_round_ms', [p for p, _ in PARTS], 'ms per speculative round'), ('per_req_s', ['prefill'] + [p for p, _ in PARTS] + ['host'], 'seconds per request')]):
        bot = np.zeros(len(keys))
        for part in order:
            v = np.array([R[kk][field][part] for kk in keys]); a.bar(xs, v, bottom=bot, color=COL[part], width=.8); bot += v
        a.set_xticks(xs); a.set_xticklabels(labels, fontsize=7); a.set_ylabel(ylabel)
        for g, x0 in ((2, 2), (4, 8)): a.annotate(rf'$\gamma={g}$', xy=(x0, -0.17), xycoords=('data', 'axes fraction'), ha='center', va='top', fontsize=9)
    ax[0].set_title('(a) per-round decomposition (synchronized timers)'); ax[1].set_title('(b) per request incl. prefill and host overhead')
    names = {**dict(PARTS), 'prefill': 'prefill', 'host': 'host / other'}; handles = [plt.Rectangle((0, 0), 1, 1, color=COL[p]) for p in ['prefill', 't_draft', 't_verify', 't_accept', 't_rollback', 'host']]
    fig.legend(handles, [names[p] for p in ['prefill', 't_draft', 't_verify', 't_accept', 't_rollback', 'host']], loc='lower center', ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(Path(out) / 'fig_t3_roundtime.pdf'); plt.close(fig)


def fig_expected(raw, out):
    pp, pc = prep_expected(raw); fig, ax = plt.subplots(1, 2, figsize=(11, 4.3)); mk = dict(zip(DRAFTS, 'osv^D')); cols = dict(math='tab:blue', familiar='tab:green', shifted='tab:orange')
    for (d, dom), g in pp.groupby(['draft', 'domain3']): ax[0].scatter(g.expected, g.empirical, marker=mk[d], c=cols[dom], s=16, alpha=.6)
    ax[0].plot([.5, 1.02], [.5, 1.02], 'k:', lw=1); ax[0].set_xlim(.55, 1.02); ax[0].set_ylim(.2, 1.03)
    ax[0].set_xlabel(r'expected acceptance $1-$TV (prefix banks, positions $\leq$64)'); ax[0].set_ylabel(r'empirical accepted/examined ($\gamma=4$)'); ax[0].set_title('(a) per prompt')
    h = [Line2D([], [], marker='o', ls='', color=c, label=n) for n, c in cols.items()] + [Line2D([], [], marker=mk[d], ls='', color='gray', label=d) for d in DRAFTS]; ax[0].legend(handles=h, fontsize=7, ncol=2, loc='lower right')
    for gam, c in ((2, 'tab:purple'), (4, 'tab:brown')):
        q = pc[pc.gamma == gam]; ax[1].scatter(q.expected, q.acc_per_examined, color=c, s=28, label=rf'$\gamma={gam}$')
    ax[1].plot([.75, .95], [.75, .95], 'k:', lw=1); ax[1].set_xlim(.77, .93); ax[1].set_ylim(.77, .93)
    ax[1].set_xlabel('expected acceptance'); ax[1].set_ylabel('empirical accepted/examined'); ax[1].set_title('(b) per draft $\\times$ workload'); ax[1].legend(fontsize=8)
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(Path(out) / 'fig_t3_expected_app.pdf'); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); ap.add_argument('--out', default='results/task3'); a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for fn in (fig_curves, fig_roundtime, fig_expected): fn(a.raw, a.out); print('wrote', fn.__name__)
