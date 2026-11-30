"""Builds paper-ready Task 3 LaTeX tables (tab_t3_*.tex) from the Kaggle outputs. No figure is (re)drawn here; PDFs are copied untouched.

    python tools/make_task3_tex.py --raw <path>/results/task3/raw --src <path>/results/task3 --out results/task3

--raw : the 'raw' folder of the Kaggle results zip     --src : the zip's results/task3 folder (for the supplied figure PDFs)
--out : the LaTeX project's results/task3 folder (tab_t3_*.tex and fig_t3_*.pdf are written here)
"""
import argparse, json, re, shutil
from pathlib import Path
import numpy as np
import pandas as pd

LAB = {'original': 'Original 0.5B', 'off_6304': 'Off-Policy (6304)', 'off_6305': 'Off-Policy (6305)', 'on_6304': 'On-Policy (6304)', 'on_6305': 'On-Policy (6305)', 'target': 'Target-Only'}
DRAFTS = ['original', 'off_6304', 'off_6305', 'on_6304', 'on_6305']
BANKS = [('teacher', 'target bank (supplied)'), ('original_draft', 'original-draft bank (supplied)'), ('exact_spec_original_gamma4', 'exact-speculative bank (ours)'),
         ('own_off_6304', 'own rollouts: Off-Policy (6304)'), ('own_on_6304', 'own rollouts: On-Policy (6304)')]
DOMS = [('math', 'Math'), ('familiar', 'Familiar extr.'), ('shifted', 'Held-out extr.')]


def tx(s):
    s = str(s).encode('ascii', 'replace').decode()
    for a, b in [('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('$', r'\$'), ('#', r'\#'), ('_', r'\_'), ('{', r'\{'), ('}', r'\}'), ('~', r'\textasciitilde{}'), ('^', r'\textasciicircum{}')]:
        s = s.replace(a, b)
    return s


def f(x, d=3):
    return '--' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'


def sci(x):
    m, e = f'{x:.1e}'.split('e'); return rf'${m}\times10^{{{int(e)}}}$'


def table(label, caption, body, size='footnotesize', resize=False, star=False, spec=None):
    env = 'table*' if star else 'table'; inner = rf'\resizebox{{\linewidth}}{{!}}{{%' + '\n' + body + '\n}' if resize else body
    return rf'\begin{{{env}}}[!htbp]' + '\n' + rf'\centering\{size}' + '\n' + inner + '\n' + rf'\caption{{{caption}}}\label{{{label}}}' + '\n' + rf'\end{{{env}}}' + '\n'


def tab(cols, header, rows, rules=()):
    out = [r'\begin{tabular}{' + cols + '}', r'\toprule', header + r' \\', r'\midrule']
    for i, r in enumerate(rows):
        if i in rules: out.append(r'\midrule')
        out.append(r + r' \\')
    return '\n'.join(out + [r'\bottomrule', r'\end{tabular}'])


def ms(vals, d=3, pm=True):
    v = np.asarray(vals, float); return f'{v.mean():.{d}f}' + (rf'{{\scriptsize$\pm${v.std(ddof=1):.{d}f}}}' if pm and len(v) > 1 else '')


def write(out, name, s): (out / name).write_text(s); print('  wrote', name)


# ------------------------------------------------------------------------------------------------ tables
def t1_sampler(raw, out):
    v = json.load(open(raw / 'sampler_validation.json')); j = pd.read_csv(raw / 'markov_joint.csv'); g = v['gate1a']; rows = []
    def dev(k): return np.abs(j[f'{k}_empirical'] - j['target_prob']).max()
    for k, nm, n in [('exact_g2', 'Exact (residual)', '100k'), ('broken_g2', r'Control: residual$\to p$', '100k'), ('exact_g3', 'Exact (residual)', '100k'), ('broken_g3', r'Control: residual$\to p$', '100k')]:
        r = g[k]; p = r['p_value']; ok = (p >= 0.01) if k.startswith('exact') else (p < 0.01)
        rows.append(f"Markov joint, len 3 & {nm} & {r['gamma']} & {n} & {r['chi2']:.1f} ({r['dof']}) & {'$<10^{-300}$' if p < 1e-300 else f'{p:.3f}'} & {f(dev(k), 4) if 'g2' in k or 'g3' in k else ''} & {'not rejected' if k.startswith('exact') else 'rejected'} \\checkmark" if ok else 'FAILED')
    e = g['exact_g3_eos']; rows.append(f"Markov + EOS truncation & Exact (residual) & {e['gamma']} & 20k & {e['chi2']:.1f} ({e['dof']}) & {e['p_value']:.3f} & -- & not rejected \\checkmark")
    b = v['gate1b']
    for k, nm in [('split_prefill_target', 'Target 1.5B'), ('split_prefill_draft', 'Draft 0.5B')]:
        r = b[k]; rows.append(rf"Split-prefill vs.\ full forward & {nm}, KV crop/advance & -- & -- & max$|\Delta$logit$|$ {r['max_abs_logit_diff']:.3f} & max$|\Delta p|$ {r['max_abs_prob_diff']:.4f} & -- & within tol.\ ({r['atol']}) \checkmark")
    rows.append(rf"Edge cases (20 $(\gamma,m)$ configs) & real models & 1,2,4,7 & -- & {b['edge_rounds']['zero_acc']} zero-acc.\ rounds & {b['edge_rounds']['full_bonus']} full+bonus & -- & all asserts \checkmark")
    rows.append(rf"Self-speculation (draft$=$target) & real model & 4 & -- & acceptance {b['self_spec_acceptance']:.3f} & -- & -- & $>0.9$ \checkmark")
    body = tab('llrrrrrl', r'Check & Sampler / model & $\gamma$ & Trials & $\chi^2$ (dof) / error & $p$ / error & $\max|\hat p-p|$ & Outcome', rows, rules=(4, 5, 7))
    cap = (r'\textbf{Sampler validation.} Pearson $\chi^2$ on the full 27-sequence joint distribution of a 3-symbol Markov toy (min.\ expected count 375 $\ge10$; fixed seeds). The exact sampler is not rejected at $p<0.01$; the control that replaces the positive residual by $p$ is rejected. '
           r'$\max|\hat p-p|$: largest deviation of an empirical joint-sequence probability. Real-model rows: FP16 logits differ by a few ulp (strict $10^{-2}$ not met; gate uses atol $0.25$, rtol $0.01$; a cache/position bug would give $O(1)$ errors).')
    write(out, 'tab_t3_sampler.tex', table('tab:t3-sampler', cap, body, resize=True, star=False))


def t2_distill(raw, out):
    C = {k: json.load(open(raw / 'distill' / f'{k}_cost.json')) for k in ['off_6304', 'off_6305', 'on_6304', 'on_6305']}; ks = list(C)
    def row(name, fn): return name + ' & ' + ' & '.join(fn(C[k]) for k in ks)
    rows = [row('Trainable LoRA / frozen params', lambda c: f"{c['params']['trainable_lora']/1e6:.2f}M / {c['params']['frozen_base']/1e6:.1f}M"),
            row('Scored tokens (math + short)', lambda c: f"{c['consumed']['math']:,} + {c['consumed']['short']:,}"),
            row('Optimizer updates (skipped/overflow)', lambda c: f"{c['n_updates']} ({c['skipped_updates']})"),
            row('Presentations / truncated at quota', lambda c: f"{c['n_presentations']} / {c['n_truncated_rollouts']}"),
            row('Mean response length (tokens)', lambda c: f"{c['mean_resp_len']:.1f}"),
            row('Teacher rollout generation (s)', lambda c: f"{c['time']['teacher_generation']:.0f}"),
            row('Student rollout generation (s)', lambda c: f"{c['time']['student_rollout']:.0f}"),
            row('Teacher scoring (s)', lambda c: f"{c['time']['teacher_scoring']:.0f}"),
            row('Student fwd+bwd+optimizer (s)', lambda c: f"{c['time']['student_fwd_bwd_opt']:.0f}"),
            row('Adapter merge (s)', lambda c: f"{c['merge_s']:.3f}"),
            row(r'\textbf{Total upfront (s)}', lambda c: rf"\textbf{{{c['total_upfront_s']:.0f}}}"),
            row('Peak VRAM, process (GB)', lambda c: f"{c['peak_vram_gb']:.1f}"),
            row(r'Merged vs.\ unmerged max$|\Delta$logit$|$', lambda c: f"{c['merge_check']['max_abs_logit_diff']:.3f}")]
    body = tab('lrrrr', r'& Off-Policy 6304 & Off-Policy 6305 & On-Policy 6304 & On-Policy 6305', rows, rules=(5, 11))
    cap = (r'\textbf{Distillation cost and bookkeeping} (40,000 teacher-scored tokens per run; LoRA $r{=}8,\alpha{=}16$ on q/k/v/o). The teacher-rollout pool (1610~s) is built once and charged to both off-policy runs. '
           r'Peak VRAM is the process-wide maximum (teacher resident) and is only indicative. Merge difference: FP16 rounding of $W{+}\frac{\alpha}{r}BA$ (strict $10^{-2}$ not met).')
    write(out, 'tab_t3_distill.tex', table('tab:t3-distill', cap, body))


def agg_bank(r, bank, rng):
    x = r[(r.bank == bank) & (r.rng == rng)]; res = {}
    for d in ['original', 'off', 'on']:
        names = ['original'] if d == 'original' else [n for n in DRAFTS if n.startswith(d)]
        res[d] = {m: [x[x.draft == n][m].mean() for n in names] for m in ['fkl', 'rkl', 'tv', 'exp_acc', 'greedy']}
    return res, int((x.draft == 'original').sum())


def t3_alignment(raw, out):
    r = pd.read_csv(raw / 'prefix_rows.csv.gz'); r['rng'] = np.where(r.position <= 64, 'a', 'b'); rows = []; rules = []
    for bank, bl in BANKS:
        A, na = agg_bank(r, bank, 'a'); B, nb = agg_bank(r, bank, 'b'); rules.append(len(rows))
        for i, (d, dl) in enumerate([('original', 'Original'), ('off', 'Off-Policy'), ('on', 'On-Policy')]):
            first = rf'\multirow{{3}}{{*}}{{\parbox{{3.3cm}}{{{bl}\\{{\scriptsize({na}/{nb} pos.)}}}}}}' if i == 0 else ''
            rows.append(f"{first} & {dl} & {ms(A[d]['fkl'])} & {ms(A[d]['rkl'])} & {ms(A[d]['tv'])} & {ms(A[d]['exp_acc'])} & {ms(A[d]['greedy'])} & {ms(B[d]['fkl'])} & {ms(B[d]['exp_acc'])}")
    hdr = r'Prefix bank (\#pos.\ $[1,64]/[65,192]$) & Draft & $D_{\mathrm{KL}}(p\|q)$ & $D_{\mathrm{KL}}(q\|p)$ & TV & $1{-}$TV & Greedy & $D_{\mathrm{KL}}(p\|q)$ & $1{-}$TV'
    body = tab('llccccccc', hdr, rows, rules=rules[1:])
    body = body.replace(r'\midrule' + '\n' + r'\textbf', r'\midrule' + '\n' + r'\textbf')
    cap = (r'\textbf{Common-prefix alignment with the target} (same prefix ids for every draft; token-weighted over all saved positions, pooled over workloads). Left block: positions $[1,64]$; right block: $[65,192]$. Off/On rows: mean$\pm$sd over the two training seeds. '
           r'$1{-}$TV is the expected one-token acceptance. Math dominates the pools; workload and position strata are in Fig.~\ref{fig:t3-align} and Table~\ref{tab:t3-align-domain-app}. Positions within a prompt are correlated, so only seed dispersion is shown.')
    write(out, 'tab_t3_alignment.tex', table('tab:t3-alignment', cap, body, resize=True))


def t3_consistency(raw, out):
    c = pd.DataFrame(json.load(open(raw / 'consistency.json'))); rows = []
    pairs = [('teacher', 'exact_spec_original_gamma4', 'supplied target vs.\\ exact-spec.'), ('target_pure_sampling', 'exact_spec_original_gamma4', 'pure target (ours) vs.\\ exact-spec.'),
             ('teacher', 'target_pure_sampling', 'supplied vs.\\ pure target (rep.\\ penalty check)'), ('original_draft', 'exact_spec_original_gamma4', 'original-draft bank vs.\\ exact-spec. (contrast)')]
    for a, b, nm in pairs:
        cells = []
        for m in ['teacher_nll', 'teacher_entropy', 'source_length']:
            x = c[(c.bank_a == a) & (c.bank_b == b) & (c.metric == m)].iloc[0]; d = 1 if m == 'source_length' else 3
            star = '' if x.consistent else r'$^{*}$'; cells.append(f'{x.mean_diff:+.{d}f} [{x.ci_lo:+.{d}f}, {x.ci_hi:+.{d}f}]{star}')
        rows.append(f'{nm} & ' + ' & '.join(cells))
    body = tab('lccc', r'Bank A vs.\ bank B (120 matched prompts) & $\Delta$ teacher NLL/token (nats) & $\Delta$ teacher entropy (nats) & $\Delta$ length (tokens)', rows, rules=(3,))
    cap = (r'\textbf{Target-vs-speculative distributional-consistency check.} Paired (per prompt) mean difference A$-$B with 95\% bootstrap CI (2000 resamples); $^{*}$: CI excludes 0. Banks drawn from the same law should give $\approx0$. '
           r'The supplied target bank differs from our pure-sampling target bank by $+0.44$ nats because Qwen\textquotesingle s default \texttt{generation\_config} (\texttt{repetition\_penalty}=1.1, top-$k$=20, top-$p$=0.8) applies unless overridden; '
           r'the exact-speculative bank is not separated from the pure target bank in length, but shows a small NLL gap (see text). The original-draft bank (a different law) is clearly separated, so the test has power.')
    write(out, 'tab_t3_consistency.tex', table('tab:t3-consistency', cap, body, resize=True))


def t4_spec(raw, out):
    t = pd.read_csv(raw / 'table4.csv'); rows = []; rules = []
    for g in [2, 4]:
        rules.append(len(rows))
        for _, x in t[t.gamma == g].iterrows():
            mem = f(x.peak_mem_gb, 2) + (r'$^{\dagger}$' if g == 2 and x.draft not in ('target', 'original') else '')
            if x.draft == 'target':
                rows.append(f"{g} & Target-Only & -- & -- & -- & 1.000 & 0 & {x.tokens_per_s:.2f} & {x.latency_s:.3f} & -- & {mem} & -- & 1.000 & --")
            else:
                be = 'none' if x.break_even_alpha == 'none' else f(float(x.break_even_alpha), 3)
                rows.append(f"{g} & {LAB[x.draft]} & {x.accepted_per_examined:.3f} & {x.accepted_per_proposed:.3f} & {x.mean_accepted_len:.2f} & {x.target_passes_per_tok:.3f} & {x.draft_passes_per_tok:.3f} & {x.tokens_per_s:.2f} & {x.latency_s:.3f} & {x.eos_rate:.2f} & {mem} & {x.S_hat:.3f} & {x.S_measured:.3f} \\scriptsize[{x.S_ci_lo:.3f}, {x.S_ci_hi:.3f}] & {be}")
    hdr = (r'$\gamma$ & Config & acc/exam. & acc/prop. & mean acc.\ len & tgt pass/tok & draft pass/tok & tok/s & latency (s) & EOS rate & peak mem (GB) & $\hat S_\gamma$ & $S_\gamma$ [95\% CI] & $\alpha^*$')
    body = tab('rlcccccccccccc', hdr, rows, rules=rules[1:])
    cp = json.load(open(raw / 'cost_params.json'))
    cap = (rf"\textbf{{Speculative decoding on the 120 held-out prompts}} (T=1, top-$p$=1, 64-token cap, EOS-aware, 2 paired repetitions, adjacent target-only runs; T4 GPU). acc/exam.: accepted per examined proposal ($\hat\alpha$); acc/prop.: accepted per proposed token. "
           rf"$\hat S_\gamma$ uses the measured $c={cp['2']['c']:.3f}$ and $v_2={cp['2']['v']:.3f}$, $v_4={cp['4']['v']:.3f}$ and each draft\textquotesingle s $\hat\alpha$; $S_\gamma$ is measured against the adjacent target-only runs (bootstrap over prompts); $\alpha^*$: break-even acceptance. "
           r"$^{\dagger}$Inflated by a stale reference in the memory probe (the previous draft was still allocated); the same-architecture drafts measure 3.84~GB at $\gamma{=}4$.")
    write(out, 'tab_t3_speculative.tex', table('tab:t3-spec', cap, body, resize=True, star=False))


def t4b_boot(raw, out):
    b = pd.read_csv(raw / 'bootstrap.csv'); rows = []; rules = []
    order = [('off_6304 vs original', 'Off 6304 vs.\\ Original'), ('off_6305 vs original', 'Off 6305 vs.\\ Original'), ('on_6304 vs original', 'On 6304 vs.\\ Original'), ('on_6305 vs original', 'On 6305 vs.\\ Original'),
             ('on_6304 vs off_6304', 'On vs.\\ Off (6304)'), ('on_6305 vs off_6305', 'On vs.\\ Off (6305)')]
    for g in [2, 4]:
        rules.append(len(rows))
        for k, nm in order:
            a = b[(b.gamma == g) & (b.comparison == k) & (b.metric == 'tokens/sec ratio')].iloc[0]; c = b[(b.gamma == g) & (b.comparison == k) & (b.metric == 'acceptance diff')].iloc[0]
            sg = lambda x: r'$^{*}$' if (x.ci_lo > 0 or x.ci_hi < 0) else ''
            ra = a.copy(); ra['ci_lo'] -= 1; ra['ci_hi'] -= 1
            rows.append(f"{g} & {nm} & {a.estimate:.3f} [{a.ci_lo:.3f}, {a.ci_hi:.3f}]{sg(ra)} & {c.estimate:+.4f} [{c.ci_lo:+.4f}, {c.ci_hi:+.4f}]{sg(c)}")
    body = tab('rlcc', r'$\gamma$ & Comparison (A vs.\ B) & tokens/s ratio A/B & $\Delta\hat\alpha$ (A$-$B)', rows, rules=rules[1:])
    cap = r'\textbf{Paired bootstrap 95\% CIs over the 120 prompts} (2000 resamples; ratio of total tokens to total time; seeds reported separately). $^{*}$: CI excludes the null (1 for ratios, 0 for differences).'
    write(out, 'tab_t3_bootstrap.tex', table('tab:t3-bootstrap', cap, body))


def t5_tasksys(raw, out):
    w = pd.read_csv(raw / 'workload.csv'); w = w[w.by == 'domain']; panels = []
    rows = []
    for g in [2, 4]:
        for dk, dl in DOMS + [('all', 'All')]:
            cells = [f"{w[(w.group == dk) & (w.gamma == g) & (w.draft == d)].S_measured.iloc[0]:.2f}/{w[(w.group == dk) & (w.gamma == g) & (w.draft == d)].acc_per_examined.iloc[0]:.2f}" for d in DRAFTS]
            rows.append(f'{g} & {dl} & ' + ' & '.join(cells))
    panels.append(r'\textbf{(a) Speculative speedup $S_\gamma$ / acceptance $\hat\alpha$ by workload}' + '\n\n' + tab('rlccccc', r'$\gamma$ & Workload & Original & Off 6304 & Off 6305 & On 6304 & On 6305', rows, rules=(4,)))
    q = pd.read_csv(raw / 'quality.csv'); rows = []
    for d in DRAFTS:
        m = q[(q.draft == d) & (q.workload == 'math')].iloc[0]; s = q[(q.draft == d) & (q.workload == 'short')].iloc[0]
        rows.append(f"{LAB[d]} & {100*m.accuracy:.1f} & {100*m.trunc_rate:.1f} & {100*s.accuracy:.1f} & {100*s.format_ok/s.n:.1f} & {100*s.trunc_rate:.1f}")
    panels.append(r'\textbf{(b) Standalone student quality} (T=1, 60 prompts each; SE $\approx$ 6 pp)' + '\n\n' + tab('lccccc', r'Draft & Math acc.\ (\%) & Math trunc.\ (\%) & Extr.\ exact (\%) & Extr.\ format (\%) & Extr.\ trunc.\ (\%)', rows))
    u = pd.read_csv(raw / 'unmerged.csv').set_index('variant'); rows = []
    for v_, nm in [('merged', 'Merged FP16 (primary)'), ('unmerged', 'Unmerged LoRA wrapper')]:
        x = u.loc[v_]; rows.append(f"{nm} & {x.draft_ms_per_pass:.1f} & {x.isolated_step_ms:.1f} & {x.tokens_per_s:.2f} & {x.acc_per_examined:.3f} & {x.merge_max_abs_logit_diff:.3f}")
    panels.append(r'\textbf{(c) Adapter wrapper overhead} (Off-Policy 6304, $\gamma{=}4$, 24 prompts)' + '\n\n' + tab('lccccc', r'Draft variant & ms / draft pass & isolated step (ms) & tok/s & $\hat\alpha$ & max$|\Delta$logit$|$', rows))
    a = pd.read_csv(raw / 'amortization.csv'); a = a[a.gamma == 4]; rows = []
    for _, x in a.iterrows():
        n1 = 'none' if x.N_break_even_vs_original == 'none' else sci(float(x.N_break_even_vs_original))
        rows.append(f"{LAB[x.draft]} & {x.upfront_s:.0f} & {x.saving_vs_original_s*1e3:+.0f} & {n1} & none ({x.saving_vs_target_s*1e3:+.0f} ms/req)")
    panels.append(r'\textbf{(d) Amortisation, $\gamma{=}4$} (per request = one 64-token generation)' + '\n\n' + tab('lcccc', r'Draft & upfront (s) & saving vs.\ Original (ms/req) & $N^*$ vs.\ Original & $N^*$ vs.\ Target-Only', rows))
    body = '\n\n\\vspace{4pt}\n'.join(panels)
    cap = (r'\textbf{Workload, standalone quality, wrapper overhead and amortisation.} (a) cells are $S_\gamma$/$\hat\alpha$; 120 runs per math cell, 60 per extraction cell. (b) standalone sampling without verification (512-token cap for math, 32 for extraction; extraction format = single-token answer). '
           r'(c) per-pass draft latency of the wrapper vs.\ merged weights. (d) $N^*$: requests needed to repay the upfront cost; the savings vs.\ Original are within bootstrap noise (Table~\ref{tab:t3-bootstrap}); at $\gamma{=}2$ every saving is negative, and no draft ever beats target-only.')
    write(out, 'tab_t3_tasksys.tex', table('tab:t3-tasksys', cap, body))


def t_qual(raw, out):
    d = json.load(open(raw / 'disagreements.json')); tr = json.load(open(raw / 'traces.json')); rows = []
    top = lambda L: f"{tx(L[0][0].replace('<|im_end|>', '<EOS>'))} {L[0][1]:.2f}"
    for x in d:
        tail = x['prefix_tail'].replace('\n', ' / ')[-42:]
        rows.append(f"{tx(x['prompt_id'].replace('SHORT-', '').replace('GSM8K-', 'G'))} & {x['position']} & \\texttt{{...{tx(tail)}}} & {top(x['top3_teacher'])} & {top(x['top3_original'])} & {top(x['top3_off_6304'])} & {top(x['top3_on_6304'])} & {x['tv_off']:.2f}/{x['tv_on']:.2f}")
    b1 = tab('lrlccccc', r'Prompt & pos. & Prefix tail & Teacher & Original & Off 6304 & On 6304 & TV off/on', rows)
    rows = []
    for x in tr:
        acc = ','.join(str(r['accepted']) for r in x['rounds'][:12]) + (r',\ldots' if len(x['rounds']) > 12 else '')
        rows.append(f"{tx(x['prompt_id'])} & {LAB[x['draft']]} & {x['n_tokens']} & {x['target_passes']} & {acc}")
    b2 = tab('llrrl', r'Prompt & Draft & tokens & target passes & accepted of $\gamma{=}4$ per round', rows, rules=(3,))
    body = r'\textbf{(a) Aligned prefix-level disagreements} (same prefix; top-1 next token and probability)' + '\n\n' + b1 + '\n\n\\vspace{4pt}\n' + r'\textbf{(b) Matched-prompt speculative traces}' + '\n\n' + b2
    cap = (r'\textbf{Qualitative cases.} (a) Prefixes with the largest off-/on-policy gap in TV on the supplied target bank; the teacher often ends the answer (\texttt{<EOS>}) where the drafts continue, and the drafts disagree with each other. '
           r'(b) Same prompt and seed: a long math derivation shows rounds with 0 and $\gamma$ accepted tokens, while a held-out extraction answer finishes in one fully accepted round.')
    write(out, 'tab_t3_qualitative.tex', table('tab:t3-qualitative', cap, body, resize=True))


# ------------------------------------------------------------------------------------------------ appendix
def app_markov(raw, out):
    j = pd.read_csv(raw / 'markov_joint.csv'); rows = [f"{r.sequence} & {r.target_prob:.5f} & {r.exact_g2_empirical:.5f} & {r.exact_g3_empirical:.5f} & {r.broken_g2_empirical:.5f} & {r.broken_g3_empirical:.5f}" for r in j.itertuples()]
    body = tab('lccccc', r'Sequence & Target $p$ & Exact $\gamma{=}2$ & Exact $\gamma{=}3$ & Control $\gamma{=}2$ & Control $\gamma{=}3$', rows)
    cap = r'\textbf{Joint 3-token sequence probabilities} over 100,000 fixed-seed trials: exact target vs.\ empirical frequency of the exact sampler and of the broken (residual$\to p$) control.'
    write(out, 'tab_t3_markov_app.tex', table('tab:t3-markov-app', cap, body, size='scriptsize'))


def app_eos(raw, out):
    e = pd.read_csv(raw / 'eos_ignored.csv'); rows = []
    for _, x in e.iterrows():
        rows.append(f"{'EOS ignored' if x['mode'] == 'eos_ignored' else 'EOS-aware'} & {x.config} & {x.tokens_per_s:.2f} & {x.mean_tokens:.0f} & {x.eos_rate:.2f} & {x.trunc_rate:.2f} & {f(x.S_measured, 3)} & {f(x.acc_per_examined, 3)} & {f(x.target_passes_per_tok, 3)}")
    body = tab('llccccccc', r'Mode & Config & tok/s & mean tokens & EOS rate & trunc.\ rate & $S_4$ & $\hat\alpha$ & tgt pass/tok', rows, rules=(4,))
    cap = r'\textbf{Fixed-64-token diagnostic} (24 math prompts, $\gamma{=}4$). On math, 64 tokens never reach EOS, so ignoring EOS leaves throughput unchanged (EOS effects arise only on short-form prompts).'
    write(out, 'tab_t3_eos_app.tex', table('tab:t3-eos-app', cap, body))


def app_outlen(raw, out):
    w = pd.read_csv(raw / 'workload.csv'); w = w[w.by == 'output_length']; rows = []
    for g in [2, 4]:
        for b in ['1-16', '17-32', '33-63', '64(cap)']:
            cells = []
            for d in DRAFTS:
                x = w[(w.group == b) & (w.gamma == g) & (w.draft == d)]
                cells.append(f"{x.S_measured.iloc[0]:.2f}/{x.acc_per_examined.iloc[0]:.2f} [{int(x.n_runs.iloc[0])}]" if len(x) else '--')
            rows.append(f'{g} & {tx(b)} & ' + ' & '.join(cells))
    body = tab('rlccccc', r'$\gamma$ & Output length & Original & Off 6304 & Off 6305 & On 6304 & On 6305', rows, rules=(4,))
    cap = r'\textbf{Speculative outcomes by actual output length.} Cells: $S_\gamma$/$\hat\alpha$ [number of runs]. Short outputs (EOS within 16 tokens) are dominated by prefill and one-round effects ($S_\gamma\approx0.6$).'
    write(out, 'tab_t3_outlen_app.tex', table('tab:t3-outlen-app', cap, body, resize=True))


def app_align_domain(raw, out):
    r = pd.read_csv(raw / 'prefix_rows.csv.gz'); r = r[r.bank == 'teacher']; r['rng'] = np.where(r.position <= 64, '[1,64]', '[65,192]'); rows = []
    for dk, dl in DOMS:
        for rg in ['[1,64]', '[65,192]']:
            x = r[(r.domain3 == dk) & (r.rng == rg)]; cells = []
            for d in ['original', 'off', 'on']:
                names = ['original'] if d == 'original' else [n for n in DRAFTS if n.startswith(d)]
                cells += [ms([x[x.draft == n].exp_acc.mean() for n in names]), ms([x[x.draft == n].fkl.mean() for n in names])]
            rows.append(f"{dl} & {rg} & {int((x.draft == 'original').sum())} & " + ' & '.join(cells))
    body = tab('llrcccccc', r'Workload & Positions & \#pos. & Orig.\ $1{-}$TV & Orig.\ $D_{\mathrm{KL}}$ & Off $1{-}$TV & Off $D_{\mathrm{KL}}$ & On $1{-}$TV & On $D_{\mathrm{KL}}$', rows)
    cap = r'\textbf{Workload $\times$ position strata} on the supplied target bank (mean$\pm$sd over seeds for Off/On). Familiar-template gains do not carry over to held-out templates; the $[65,192]$ extraction strata contain few positions.'
    write(out, 'tab_t3_align_domain_app.tex', table('tab:t3-align-domain-app', cap, body, resize=True))


def app_time(raw, out):
    d = pd.read_csv(raw / 'decomp.csv'); s = pd.read_csv(raw / 'spec_runs.csv'); rows = []
    for g in [2, 4]:
        for n in DRAFTS:
            x = d[(d.gamma == g) & (d.draft == n)]; rr = x.rounds.sum(); parts = [1e3 * x[k].sum() / rr for k in ['t_draft', 't_verify', 't_accept', 't_rollback']]
            host = (x.time.sum() - x.t_prefill.sum() - sum(x[k].sum() for k in ['t_draft', 't_verify', 't_accept', 't_rollback'])) / len(x)
            rows.append(f"{g} & {LAB[n]} & {parts[0]:.1f} & {parts[1]:.1f} & {parts[2]:.2f} & {parts[3]:.1f} & {sum(parts):.1f} & {1e3*x.t_prefill.mean():.0f} & {1e3*host:.0f} & {x.tokens.sum()/rr:.2f}")
    ss = s[(s.draft == 'original')]; rows.append(rf"--- & Target-only decode ({1e3*(ss.tgt_time.mean()):.0f}\,ms/request) & \multicolumn{{8}}{{l}}{{{1e3*ss.tgt_time.sum()/ss.tgt_tokens.sum():.1f} ms per output token (end-to-end)}}")
    body = tab('rlcccccccc', r'$\gamma$ & Draft & draft (ms) & verify (ms) & accept (ms) & rollback/adv.\ (ms) & round total (ms) & prefill (ms/req) & host (ms/req) & tokens/round', rows, rules=(5, 10))
    cap = (r'\textbf{Four-part per-round timing decomposition} (synchronized timers, repetition 0, 120 prompts) with prefill and host overhead per request. Draft proposal cost scales with $\gamma$ ($\approx$32~ms per pass); the cache-advance pass after fully accepted rounds sits in the rollback column. '
           r'Tokens per round $\times$ target ms/token vs.\ round total reproduces the measured $S_\gamma\approx0.8$. Warm-up is excluded from all timings.')
    write(out, 'tab_t3_time_app.tex', table('tab:t3-time-app', cap, body, resize=True))


def t4_spec(raw, out):          # overrides the earlier one-panel version: two stacked panels so nothing needs shrinking
    t = pd.read_csv(raw / 'table4.csv'); ra, rb = [], []; rules = []
    for g in [2, 4]:
        rules.append(len(ra))
        for _, x in t[t.gamma == g].iterrows():
            mem = f(x.peak_mem_gb, 2) + (r'$^{\dagger}$' if g == 2 and x.draft not in ('target', 'original') else '')
            if x.draft == 'target':
                ra.append(f"{g} & Target-Only & -- & -- & -- & 1.000 & 0 & --"); rb.append(f"{g} & Target-Only & {x.tokens_per_s:.2f} & {x.latency_s:.3f} & {mem} & -- & 1.000 & --")
            else:
                be = 'none' if x.break_even_alpha == 'none' else f(float(x.break_even_alpha), 3)
                ra.append(f"{g} & {LAB[x.draft]} & {x.accepted_per_examined:.3f} & {x.accepted_per_proposed:.3f} & {x.mean_accepted_len:.2f} & {x.target_passes_per_tok:.3f} & {x.draft_passes_per_tok:.3f} & {x.eos_rate:.2f}")
                rb.append(f"{g} & {LAB[x.draft]} & {x.tokens_per_s:.2f} & {x.latency_s:.3f} & {mem} & {x.S_hat:.3f} & {x.S_measured:.3f} [{x.S_ci_lo:.3f}, {x.S_ci_hi:.3f}] & {be}")
    pa = tab('rlccccccc'[:8] if False else 'rlcccccc', r'$\gamma$ & Config & acc/exam. $\hat\alpha$ & acc/prop. & mean acc.\ len & tgt pass/tok & draft pass/tok & EOS rate', ra, rules=rules[1:])
    pb = tab('rlcccccc', r'$\gamma$ & Config & tok/s & latency (s) & peak mem (GB) & $\hat S_\gamma$ & $S_\gamma$ [95\% CI] & $\alpha^*$', rb, rules=rules[1:])
    cp = json.load(open(raw / 'cost_params.json'))
    body = r'\textbf{(a) Acceptance and verification work}' + '\n\n' + pa + '\n\n\\vspace{4pt}\n' + r'\textbf{(b) Throughput, memory and speedup}' + '\n\n' + pb
    cap = (rf"\textbf{{Speculative decoding on the 120 held-out prompts}} (T=1, top-$p$=1, 64-token cap, EOS-aware, 2 paired repetitions, adjacent target-only runs; T4 GPU). acc/exam.: accepted per examined proposal ($\hat\alpha$); acc/prop.: accepted per proposed token. "
           rf"$\hat S_\gamma$ uses the measured $c={cp['2']['c']:.3f}$, $v_2={cp['2']['v']:.3f}$, $v_4={cp['4']['v']:.3f}$ and each draft\textquotesingle s $\hat\alpha$; $S_\gamma$ is measured against the adjacent target-only runs (95\% bootstrap CI over prompts); $\alpha^*$: break-even acceptance. "
           r"$^{\dagger}$Inflated by a stale reference in the memory probe (the previous draft was still allocated); same-architecture drafts measure 3.84~GB at $\gamma{=}4$.")
    write(out, 'tab_t3_speculative.tex', table('tab:t3-spec', cap, body))


def t_qual(raw, out):           # overrides the earlier version: narrower, no resizing
    d = json.load(open(raw / 'disagreements.json')); tr = json.load(open(raw / 'traces.json')); rows = []
    top = lambda L: f"{tx(L[0][0].replace('<|im_end|>', '<EOS>').strip() or '(ws)')} {L[0][1]:.2f}"
    for x in d:
        tail = x['prefix_tail'].replace('\n', ' / ')[-34:]
        rows.append(f"{tx(x['prompt_id'].replace('SHORT-', '').replace('GSM8K-', 'G'))} & {x['position']} & \\texttt{{...{tx(tail)}}} & {top(x['top3_teacher'])} & {top(x['top3_off_6304'])} & {top(x['top3_on_6304'])}")
    b1 = tab('lrp{3.6cm}ccc', r'Prompt & pos. & Prefix tail & Teacher & Off 6304 & On 6304', rows)
    rows = []
    for x in tr:
        acc = ','.join(str(r['accepted']) for r in x['rounds'][:10]) + (r',\ldots' if len(x['rounds']) > 10 else '')
        rows.append(f"{tx(x['prompt_id'])} & {LAB[x['draft']]} & {x['n_tokens']} & {x['target_passes']} & {acc}")
    b2 = tab('llrrl', r'Prompt & Draft & tokens & target passes & accepted of $\gamma{=}4$ per round', rows, rules=(3,))
    body = r'\textbf{(a) Aligned prefix-level disagreements} (same prefix; top-1 next token and probability)' + '\n\n' + b1 + '\n\n\\vspace{4pt}\n' + r'\textbf{(b) Matched-prompt speculative traces}' + '\n\n' + b2
    cap = (r'\textbf{Qualitative cases.} (a) Prefixes with the largest off-/on-policy gap in TV on the supplied target bank; the teacher often ends the answer (\texttt{<EOS>}) where the drafts continue, and the two drafts disagree with each other. '
           r'(b) Same prompt and seed: a long math derivation shows rounds with 0 and $\gamma$ accepted tokens, while a held-out extraction answer finishes in one fully accepted round.')
    write(out, 'tab_t3_qualitative.tex', table('tab:t3-qualitative', cap, body, size='scriptsize'))


FIGS = {'main_report/fig_1_distillation_curves.pdf': 'fig_t3_curves.pdf', 'main_report/fig_2_alignment_by_domain_pos.pdf': 'fig_t3_align.pdf', 'main_report/fig_3_round_time_decomposition.pdf': 'fig_t3_roundtime.pdf',
        'appendix/fig_A1_isolated_step_scaling.pdf': 'fig_t3_isolated_app.pdf', 'appendix/fig_A2_expected_vs_empirical_acceptance.pdf': 'fig_t3_expected_app.pdf', 'appendix/fig_A3_amortization_curves.pdf': 'fig_t3_amortization_app.pdf'}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); ap.add_argument('--src', required=True); ap.add_argument('--out', default='results/task3'); a = ap.parse_args()
    raw, src, out = Path(a.raw), Path(a.src), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for fn in [t1_sampler, t2_distill, t3_alignment, t3_consistency, t4_spec, t4b_boot, t5_tasksys, t_qual, app_markov, app_eos, app_outlen, app_align_domain, app_time]: fn(raw, out)
    for s_, d_ in FIGS.items():            # supplied PDFs are copied untouched, and never overwrite a regenerated file
        if not (out / d_).exists(): shutil.copy(src / s_, out / d_)
    print('done')
