"""Builds the two-tier outputs from results/task3/raw: main_report (required evidence) and appendix (diagnostics).

Every artefact is generated independently; a missing input only skips that artefact (printed as WARN) so partial runs still yield what exists.
Usage:  python -m task3.plot_task3 --out_dir results/task3
"""
from __future__ import annotations
import argparse, glob, json, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

POS_BINS = ['[1,16]', '[17,32]', '[33,64]', '[65,192]']
DOM_LABEL = {'math': 'Math', 'familiar': 'Familiar extraction', 'shifted': 'Held-out extraction'}
BANK_LABEL = {'teacher': 'target bank (supplied)', 'original_draft': 'original-draft bank (supplied)', 'exact_spec_original_gamma4': 'exact-speculative bank (ours)',
              'target_pure_sampling': 'pure-sampling target control (ours)'}


def label(n):
    if n == 'original': return 'Original 0.5B'
    if n == 'target': return 'Target-Only'
    if n.startswith('own_'): return f'own rollouts: {label(n[4:])}'
    m, s = n.split('_'); return f'{"Off-Policy" if m == "off" else "On-Policy"} ({s})'


def tex_escape(s): return str(s).replace('\\', '\\textbackslash{}').replace('&', '\\&').replace('%', '\\%').replace('_', '\\_').replace('#', '\\#').replace('$', '\\$')


def df_to_tex(df: pd.DataFrame, fmt='{:.4g}'):
    def f(v): return fmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else ('--' if (isinstance(v, float) and pd.isna(v)) else tex_escape(v))
    lines = ['\\begin{tabular}{' + 'l' * len(df.columns) + '}', '\\hline', ' & '.join(tex_escape(c) for c in df.columns) + ' \\\\', '\\hline']
    lines += [' & '.join(f(v) for v in row) + ' \\\\' for row in df.itertuples(index=False)]
    return '\n'.join(lines + ['\\hline', '\\end{tabular}'])


def save_table(df, d: Path, name: str):
    d.mkdir(parents=True, exist_ok=True); df.to_csv(d / f'{name}.csv', index=False); (d / f'{name}.tex').write_text(df_to_tex(df)); print(f'  wrote {d.name}/{name}.csv/.tex ({len(df)} rows)')


def save_fig(fig, d: Path, name: str):
    d.mkdir(parents=True, exist_ok=True); fig.tight_layout(); fig.savefig(d / f'{name}.pdf'); fig.savefig(d / f'{name}.png', dpi=200); plt.close(fig); print(f'  wrote {d.name}/{name}.pdf/.png')


def rd(raw: Path, name, **kw):
    p = raw / name
    if not p.exists(): raise FileNotFoundError(p)
    return pd.read_csv(p, **kw)


# ----------------------------------------------------------------------------- main report
def table_1(raw, main):
    v = json.load(open(raw / 'sampler_validation.json')); rows = []; g1a = v['gate1a']
    for key, r in g1a.items():
        broken = key.startswith('broken'); rows.append(dict(check='3-symbol Markov joint (len 3)', sampler='broken (residual->p)' if broken else 'exact', gamma=r['gamma'], trials=r['n'], chi2=r['chi2'], dof=r['dof'], p_value=r['p_value'],
                                                            min_expected_count=r['min_expected'], requirement='p<0.01 (must reject)' if broken else 'p>=0.01 (must not reject)', passed=bool(r['p_value'] < 0.01) if broken else bool(r['p_value'] >= 0.01)))
    for k, r in v['gate1b'].items():
        if k.startswith('split_prefill'): rows.append(dict(check=f'split-prefill vs full forward ({k.split("_")[-1]})', sampler='KV crop/advance', max_abs_logit_diff=r['max_abs_logit_diff'], requirement=f'allclose atol={r["atol"]}, rtol={r["rtol"]}', passed=r['within_tol']))
    g = v['gate1b']; rows.append(dict(check='edge cases (variable gamma, max_new, EOS, 0-accept, full+bonus)', sampler='real models', requirement='all asserts', passed=bool(g.get('passed')), note=f"edge rounds {g.get('edge_rounds')}, self-spec acc {g.get('self_spec_acceptance', float('nan')):.3f}"))
    save_table(pd.DataFrame(rows), main, 'table_1_sampler_validation')


def fig_1(raw, main):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); col = dict(off='tab:blue', on='tab:red'); ls = {}
    for f in sorted(glob.glob(str(raw / 'distill' / '*_updates.csv'))):
        m, s, _ = Path(f).stem.split('_'); u = pd.read_csv(f); ls.setdefault(s, ['-', '--', ':'][len(ls) % 3])
        for a in ax: a.plot(np.r_[0, u.tokens], np.r_[np.nan, u.loss], ls[s], color=col[m], label=f'{"Off" if m == "off" else "On"}-policy ({s})', lw=1.4)
    ax[0].set_title('Forward-KL training loss vs. teacher-scored tokens'); ax[1].set_title('same, log-scale'); ax[1].set_yscale('log')
    for a in ax: a.set_xlabel('teacher-scored response tokens'); a.set_ylabel('mean KL(p_T || q) per token [nats]'); a.grid(alpha=.3)
    ax[0].legend(fontsize=8); save_fig(fig, main, 'fig_1_distillation_curves')


def table_2(raw, main):
    rows = []
    for f in sorted(glob.glob(str(raw / 'distill' / '*_cost.json'))):
        c = json.load(open(f)); t = c['time']
        rows.append(dict(method='off-policy' if c['method'] == 'off' else 'on-policy', seed=c['seed'], trainable_lora_params=c['params']['trainable_lora'], frozen_params=c['params']['frozen_base'], tokens_math=c['consumed']['math'], tokens_short=c['consumed']['short'],
                         optimizer_updates=c['n_updates'], skipped_overflow_updates=c['skipped_updates'], truncated_rollouts=c['n_truncated_rollouts'], teacher_rollout_s=t['teacher_generation'], student_rollout_s=t['student_rollout'],
                         teacher_scoring_s=t['teacher_scoring'], student_fwd_bwd_opt_s=t['student_fwd_bwd_opt'], merge_s=c['merge_s'], total_upfront_s=c['total_upfront_s'], train_loop_wall_s=c['train_wall_s'], peak_vram_gb=c['peak_vram_gb'],
                         merge_max_abs_logit_diff=c['merge_check']['max_abs_logit_diff']))
    if not rows: raise FileNotFoundError('distill costs')
    save_table(pd.DataFrame(rows), main, 'table_2_distillation_costs')


def table_3(raw, main):
    r = rd(raw, 'prefix_rows.csv.gz'); r['positions'] = np.where(r.position <= 64, '[1,64]', '[65,192]'); rows = []
    for keys, g in r.groupby(['bank', 'draft', 'domain3', 'positions']):
        rows.append(dict(bank=keys[0], draft=label(keys[1]), domain=DOM_LABEL[keys[2]], positions=keys[3], n_positions=len(g), fwd_KL=g.fkl.mean(), rev_KL=g.rkl.mean(), TV=g.tv.mean(), expected_acceptance=g.exp_acc.mean(), greedy_agreement=g.greedy.mean()))
    t = pd.DataFrame(rows); save_table(t, main, 'table_3_prefix_alignment')
    # seed dispersion (appendix): across training seeds, per method
    t2 = r.assign(method=r.draft.str.split('_').str[0]).groupby(['bank', 'draft', 'domain3']).agg(fkl=('fkl', 'mean'), acc=('exp_acc', 'mean')).reset_index()
    save_table(t2, main.parent / 'appendix', 'table_A3_prefix_alignment_per_seed')


def fig_2(raw, main):
    r = rd(raw, 'prefix_rows.csv.gz'); r = r[r.bank == 'teacher']; fig, ax = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for j, dom in enumerate(['math', 'familiar', 'shifted']):
        for d in sorted(r.draft.unique()):
            g = r[(r.domain3 == dom) & (r.draft == d)].groupby('bin')[['exp_acc', 'fkl']].mean().reindex(POS_BINS)
            ax[0, j].plot(POS_BINS, g.exp_acc, 'o-', label=label(d)); ax[1, j].plot(POS_BINS, g.fkl, 'o-', label=label(d))
        ax[0, j].set_title(DOM_LABEL[dom]); ax[1, j].set_xlabel('response position bin')
    ax[0, 0].set_ylabel('expected acceptance (1 - TV)'); ax[1, 0].set_ylabel('forward KL(p_T || q)'); ax[0, 0].legend(fontsize=7)
    for a in ax.ravel(): a.grid(alpha=.3)
    save_fig(fig, main, 'fig_2_alignment_by_domain_pos')


def table_4(raw, main):
    t = rd(raw, 'table4.csv'); b = rd(raw, 'bootstrap.csv'); save_table(t, main, 'table_4_speculative_main'); save_table(b, main, 'table_4b_paired_bootstrap_cis')


def fig_3(raw, main):
    d = rd(raw, 'decomp.csv'); fig, ax = plt.subplots(1, 2, figsize=(13, 4.2)); parts = [('t_draft', 'draft proposals'), ('t_verify', 'target verification'), ('t_accept', 'accept/residual/bonus'), ('t_rollback', 'KV rollback/advance')]
    g = d.groupby(['gamma', 'draft'])[['t_draft', 't_verify', 't_accept', 't_rollback', 'rounds', 't_prefill', 'time']].sum().reset_index(); x = np.arange(len(g)); lab = [f'g={r.gamma}\n{label(r.draft)}'.replace(' ', '\n', 1) for r in g.itertuples()]
    bot = np.zeros(len(g))
    for k, nm in parts: v = 1e3 * g[k] / g.rounds; ax[0].bar(x, v, bottom=bot, label=nm); bot += v.values
    ax[0].set_ylabel('ms per speculative round'); ax[0].set_title('(a) per-round decomposition'); ax[0].legend(fontsize=8)
    n = d.groupby(['gamma', 'draft']).size().values; bot = np.zeros(len(g)); host = g.time - g.t_prefill - g[[k for k, _ in parts]].sum(1)
    for nm, v in [('prefill', g.t_prefill)] + [(nm, g[k]) for k, nm in parts] + [('host/other', host)]:
        ax[1].bar(x, v / n, bottom=bot, label=nm); bot += (v / n).values
    ax[1].set_ylabel('seconds per request'); ax[1].set_title('(b) per request incl. prefill & host overhead'); ax[1].legend(fontsize=7)
    for a in ax: a.set_xticks(x); a.set_xticklabels(lab, fontsize=6)
    save_fig(fig, main, 'fig_3_round_time_decomposition')


def table_5(raw, main):
    rows = []; names = None
    try:
        w = rd(raw, 'workload.csv'); names = w.draft.unique()
        for r in w[w.by == 'domain'].itertuples(): rows.append(dict(section='workload speedup', config=label(r.draft), setting=f'{DOM_LABEL.get(r.group, "All")} gamma={r.gamma}', metric='S_measured', value=r.S_measured))
        for r in w[w.by == 'domain'].itertuples(): rows.append(dict(section='workload acceptance', config=label(r.draft), setting=f'{DOM_LABEL.get(r.group, "All")} gamma={r.gamma}', metric='accepted/examined', value=r.acc_per_examined))
    except FileNotFoundError as e: print('  WARN', e)
    try:
        q = rd(raw, 'quality.csv')
        for r in q.itertuples():
            rows += [dict(section='standalone quality', config=label(r.draft), setting=f'{r.workload} cap={r.cap}', metric=m, value=getattr(r, m)) for m in ('accuracy', 'trunc_rate', 'extractable', 'format_ok')]
    except FileNotFoundError as e: print('  WARN', e)
    try:
        u = rd(raw, 'unmerged.csv')
        for r in u.itertuples():
            rows += [dict(section='merged vs unmerged', config=r.variant, setting='off_6304 gamma=4', metric=m, value=getattr(r, m)) for m in ('draft_ms_per_pass', 'isolated_step_ms', 'tokens_per_s')]
            rows += [dict(section='merged vs unmerged', config=r.variant, setting='numerical error', metric='max_abs_logit_diff', value=r.merge_max_abs_logit_diff)]
    except FileNotFoundError as e: print('  WARN', e)
    try:
        a = rd(raw, 'amortization.csv')
        for r in a.itertuples():
            rows += [dict(section='amortization', config=label(r.draft), setting=f'gamma={r.gamma}', metric=m, value=getattr(r, m)) for m in ('upfront_s', 'saving_vs_original_s', 'saving_vs_target_s', 'N_break_even_vs_original', 'N_break_even_vs_target')]
    except FileNotFoundError as e: print('  WARN', e)
    if not rows: raise FileNotFoundError('no step-7 outputs')
    save_table(pd.DataFrame(rows), main, 'table_5_workload_standalone_amortization')


def qualitative(raw, main):
    out = dict(prefix_disagreements=json.load(open(raw / 'disagreements.json')) if (raw / 'disagreements.json').exists() else [],
               speculative_traces=json.load(open(raw / 'traces.json')) if (raw / 'traces.json').exists() else [],
               distributional_consistency=json.load(open(raw / 'consistency.json')) if (raw / 'consistency.json').exists() else [])
    (main / 'qualitative_cases.json').write_text(json.dumps(out, indent=2)); print('  wrote main_report/qualitative_cases.json')


# ----------------------------------------------------------------------------- appendix
def fig_A1(raw, app):
    s = rd(raw, 'isolated_sweep.csv'); fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for m in ('draft', 'target'): g = s[(s.model == m) & (s.kind == 'step')]; ax[0].errorbar(g.ctx, g.ms, g.ms_std, marker='o', label=f'{m} step')
    t = s[s.model == 'target']
    for k in [k for k in t.kind.unique() if k.startswith('verify')]: g = t[t.kind == k]; ax[0].plot(g.ctx, g.ms, 's--', label=f'target {k} ({int(g.n_tokens.iloc[0])} tok)')
    ax[0].set_ylabel('ms'); ax[0].set_title('isolated decode latency'); ax[0].legend(fontsize=7)
    c = s[(s.model == 'draft') & (s.kind == 'step')].set_index('ctx').ms / s[(s.model == 'target') & (s.kind == 'step')].set_index('ctx').ms; ax[1].plot(c.index, c.values, 'o-'); ax[1].set_title('c = draft step / target step')
    for k in [k for k in t.kind.unique() if k.startswith('verify')]: g = t[t.kind == k].set_index('ctx').ms / t[t.kind == 'step'].set_index('ctx').ms; ax[2].plot(g.index, g.values, 's-', label=f'v_gamma ({k})')
    ax[2].set_title('v_gamma = verification / target step'); ax[2].legend(fontsize=7)
    for a in ax: a.set_xlabel('context length (tokens)'); a.grid(alpha=.3); a.set_xscale('log', base=2)
    save_fig(fig, app, 'fig_A1_isolated_step_scaling')


def fig_A2(raw, app):
    p = rd(raw, 'prefix_rows.csv.gz'); s = rd(raw, 'spec_runs.csv'); p = p[(p.bank.isin(['teacher', 'exact_spec_original_gamma4'])) & (p.position <= 64)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); mk = dict(zip(sorted(s.draft.unique()), 'osv^D<>')); cols = dict(math='tab:blue', familiar='tab:green', shifted='tab:orange')
    e = p.groupby(['draft', 'prompt_id', 'domain3']).exp_acc.mean().rename('expected').reset_index(); s4 = s[s.gamma == 4].groupby(['draft', 'prompt_id']).agg(a=('accepted', 'sum'), x=('examined', 'sum')).reset_index(); s4['empirical'] = s4.a / s4.x
    m = e.merge(s4, on=['draft', 'prompt_id'])
    for (d, dom), g in m.groupby(['draft', 'domain3']): ax[0].scatter(g.expected, g.empirical, marker=mk[d], c=cols[dom], s=18, alpha=.7)
    ax[0].plot([0, 1], [0, 1], 'k:', lw=1); ax[0].set_xlabel('expected acceptance 1-TV (prefix banks, positions<=64)'); ax[0].set_ylabel('empirical accepted/examined (gamma=4)'); ax[0].set_title('per prompt (colour=workload, marker=draft)')
    r = p.groupby(['draft', 'domain3']).exp_acc.mean().rename('expected').reset_index(); w = rd(raw, 'workload.csv'); w = w[(w.by == 'domain') & (w.group != 'all')]
    for g_, off in ((2, -.2), (4, .2)):
        mm = r.merge(w[w.gamma == g_].rename(columns={'group': 'domain3'}), on=['draft', 'domain3']); ax[1].scatter(mm.expected, mm.acc_per_examined, label=f'gamma={g_}', s=25)
    ax[1].plot([0, 1], [0, 1], 'k:', lw=1); ax[1].set_xlabel('expected acceptance'); ax[1].set_ylabel('empirical accepted/examined'); ax[1].set_title('per draft x workload'); ax[1].legend()
    for a in ax: a.grid(alpha=.3)
    save_fig(fig, app, 'fig_A2_expected_vs_empirical_acceptance')


def table_A1(raw, app): save_table(rd(raw, 'eos_ignored.csv'), app, 'table_A1_eos_ignored_diagnostic')


def table_A2(raw, app): save_table(rd(raw, 'markov_joint.csv'), app, 'table_A2_markov_joint_distribution')


def fig_A3(raw, app):
    a = rd(raw, 'amortization.csv'); N = np.logspace(0, 5, 200); fig, ax = plt.subplots(figsize=(6.5, 4.4)); a = a.copy()
    best = a.loc[a.groupby('draft').saving_vs_target_s.idxmax()]; first = best.iloc[0]
    ax.plot(N, N * first.time_target / 3600, 'k-', label='Target-only'); ax.plot(N, N * first.time_original / 3600, 'k--', label='Original speculative (no training)')
    for r in best.itertuples(): ax.plot(N, (r.upfront_s + N * r.time_spec) / 3600, label=f'{label(r.draft)} (gamma={r.gamma}, incl. upfront)')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('requests served (64-token cap)'); ax.set_ylabel('cumulative wall-clock [hours]'); ax.grid(alpha=.3, which='both'); ax.legend(fontsize=7); save_fig(fig, app, 'fig_A3_amortization_curves')


def main(out_dir='results/task3'):
    out = Path(out_dir); raw, m, a = out / 'raw', out / 'main_report', out / 'appendix'
    jobs = [(table_1, m), (fig_1, m), (table_2, m), (table_3, m), (fig_2, m), (table_4, m), (fig_3, m), (table_5, m), (qualitative, m), (fig_A1, a), (fig_A2, a), (table_A1, a), (table_A2, a), (fig_A3, a)]
    for fn, d in jobs:
        try: fn(raw, d)
        except Exception as e: print(f'  WARN {fn.__name__} skipped: {type(e).__name__}: {e}'); traceback.print_exc(limit=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out_dir', default='results/task3'); main(ap.parse_args().out_dir)
