"""Steps 2, 6 and 7: baseline, post-distillation speculative execution, workload / cost analysis.

Timing protocol
  * every number is wall-clock with torch.cuda.synchronize() on both sides;
  * main throughput runs time whole requests only (prefill + decode); a separate *timed* pass (rep 0) inserts synchronized timers between the four
    phases of every round (draft proposals | target verification | accept+residual+bonus | cache rollback/advance) and is used for the decomposition;
  * each speculative run is paired with an ADJACENT target-only run (same prompt, same repetition, order alternated), conditions are rotated
    (Latin-square style) per prompt/repetition to counterbalance clock/thermal drift;
  * c and v_gamma come from the isolated step benchmark (v_gamma = time of the (gamma+1)-token verification pass / one target step).
"""
from __future__ import annotations
import json, re
import numpy as np
import pandas as pd
import torch
from .config import Cfg, build_prompt_ids, get_eos_ids, load_test_prompts, read_jsonl, sync_now, write_json, TEACHER_NAME, STUDENT_NAME
from .distillation import draft_label, draft_names, load_drafts, load_lm, load_tok
from .lora_utils import inject_lora, load_lora_state
from .sampler import SpecDecoder, target_only_generate

BENCH_SEED = 20260315


# ============================================================================= analytic model
def s_hat(alpha, c, v, gamma):
    return (1.0 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even_alpha(c, v, gamma):
    """Smallest alpha in [0,1] with 1 + sum_{j<=gamma} alpha^j > gamma*c + v; None if even alpha=1 (1+gamma) does not exceed it."""
    thr = gamma * c + v
    if 1 + gamma <= thr: return None
    if 1 > thr: return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if 1 + sum(mid ** j for j in range(1, gamma + 1)) > thr: hi = mid
        else: lo = mid
    return hi


# ============================================================================= isolated step costs
def _time_fn(fn, reps, warm=3):
    for _ in range(warm): fn()
    ts = []
    for _ in range(reps): t = sync_now(); fn(); ts.append(sync_now() - t)
    return float(np.mean(ts) * 1e3), float(np.std(ts) * 1e3)


@torch.no_grad()
def isolated_sweep(cfg: Cfg, models: dict):
    """Single-step decode and (gamma+1)-token verification latency (ms) at several context lengths."""
    from transformers import DynamicCache
    rows = []; vocab = next(iter(models.values())).config.vocab_size
    for ctx in cfg.sweep_ctx:
        ids = torch.randint(0, vocab, (1, ctx + 8), generator=torch.Generator().manual_seed(ctx)).to(cfg.device)
        for name, m in models.items():
            cache = DynamicCache(); m(input_ids=ids[:, :ctx], past_key_values=cache, use_cache=True, logits_to_keep=1)
            def step(): m(input_ids=ids[:, ctx:ctx + 1], past_key_values=cache, use_cache=True); cache.crop(ctx)
            mean, std = _time_fn(step, cfg.sweep_reps); rows.append(dict(model=name, ctx=ctx, kind='step', n_tokens=1, ms=mean, ms_std=std))
            for g in cfg.gammas:
                def ver(): m(input_ids=ids[:, ctx:ctx + g + 1], past_key_values=cache, use_cache=True); cache.crop(ctx)
                mean, std = _time_fn(ver, cfg.sweep_reps); rows.append(dict(model=name, ctx=ctx, kind=f'verify_g{g}', n_tokens=g + 1, ms=mean, ms_std=std))
            del cache
    return pd.DataFrame(rows)


def cost_params(sweep: pd.DataFrame, gamma: int, ctx_ref: int = 256):
    ctxs = sorted(sweep.ctx.unique()); ctx = min(ctxs, key=lambda c: abs(c - ctx_ref)); g = lambda m, k: float(sweep[(sweep.model == m) & (sweep.ctx == ctx) & (sweep.kind == k)].ms.iloc[0])
    return dict(c=g('draft', 'step') / g('target', 'step'), v=g('target', f'verify_g{gamma}') / g('target', 'step'), ctx=int(ctx),
                draft_ms=g('draft', 'step'), target_ms=g('target', 'step'))


# ============================================================================= conditions runner
def _row(res, max_new, **meta):
    rds = res.get('rounds'); tok = len(res['tokens'])
    r = dict(tokens=tok, time=res['t_total'], t_prefill=res['t_prefill'], eos=int(res['eos_hit']), truncated=int((not res['eos_hit']) and tok >= max_new), target_passes=res['target_passes'], **meta)
    if rds is not None:
        r.update(rounds=len(rds), accepted=sum(x['n'] for x in rds), examined=sum(x['examined'] for x in rds), proposed=sum(x['k'] for x in rds), draft_passes=res['draft_passes'],
                 full_bonus=sum(int(x['bonus']) for x in rds), zero_acc=sum(int(x['k'] > 0 and x['n'] == 0) for x in rds), k_sum=sum(x['k'] for x in rds),
                 t_draft=sum(x['t_draft'] for x in rds), t_verify=sum(x['t_verify'] for x in rds), t_accept=sum(x['t_accept'] for x in rds), t_rollback=sum(x['t_rollback'] for x in rds))
    return r


@torch.no_grad()
def run_conditions(cfg, tok, target, drafts, prompts, gammas, reps, eos_ids, max_new, ignore_eos=False, timed=False, with_target=True, label='main', verbose=True):
    dev = cfg.device; names = list(drafts); conds = [(d, g) for d in names for g in gammas]
    decs = {d: SpecDecoder(target, drafts[d], eos_ids, cfg.temperature) for d in names}; ids = [torch.tensor([build_prompt_ids(tok, p['text'])], device=dev) for p in prompts]
    for d in names:                                                   # warm-up (kernel selection, allocator) outside the timed region
        decs[d].generate(ids[0], 12, 4, torch.Generator(device=dev).manual_seed(0)); target_only_generate(target, ids[0], 12, torch.Generator(device=dev).manual_seed(0), eos_ids)
    rows = []
    for rep in range(reps):
        for i, p in enumerate(prompts):
            order = conds[(i + 3 * rep) % len(conds):] + conds[:(i + 3 * rep) % len(conds)]
            if (i + rep) % 2: order = order[::-1]
            seed = BENCH_SEED + rep * 100_003 + i * 101
            for ci, (d, g) in enumerate(order):
                def run_t(): return target_only_generate(target, ids[i], max_new, torch.Generator(device=dev).manual_seed(seed + 7), eos_ids, cfg.temperature, ignore_eos)
                def run_s(): return decs[d].generate(ids[i], max_new, g, torch.Generator(device=dev).manual_seed(seed), ignore_eos, timed)
                tf = with_target and ((ci + i + rep) % 2 == 0)
                if with_target and tf: tr = run_t()
                sr = run_s()
                if with_target and not tf: tr = run_t()
                row = _row(sr, max_new, draft=d, gamma=g, rep=rep, prompt_idx=i, prompt_id=p['id'], domain=p['domain'], order_pos=ci, target_first=int(tf), label=label)
                if with_target: row.update(tgt_tokens=len(tr['tokens']), tgt_time=tr['t_total'], tgt_eos=int(tr['eos_hit']))
                rows.append(row)
        if verbose: print(f'[{label}] rep {rep + 1}/{reps} done ({len(rows)} runs)', flush=True)
    return pd.DataFrame(rows)


# ============================================================================= bootstrap
def bootstrap_ratio(arrs, fn, n_boot, seed=0):
    n = len(next(iter(arrs.values()))); idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    est = fn({k: v.sum() for k, v in arrs.items()}); boots = fn({k: v[idx].sum(1) for k, v in arrs.items()})
    lo, hi = np.percentile(boots, [2.5, 97.5]); return float(est), float(lo), float(hi)


def per_prompt(df, d, g):
    x = df[(df.draft == d) & (df.gamma == g)].groupby('prompt_idx')[['tokens', 'time', 'accepted', 'examined', 'proposed', 'tgt_tokens', 'tgt_time']].sum().sort_index(); return x


def _tps(a, tk, tm): return a[tk] / a[tm]


def bootstrap_table(df, names, gammas, n_boot):
    """Paired (over prompts) 95% bootstrap CIs: throughput ratio, acceptance difference, speedup vs adjacent target-only."""
    out = []; seeds = sorted({n.split('_')[1] for n in names if n != 'original'})
    for g in gammas:
        P = {d: per_prompt(df, d, g) for d in names}
        for d in names:
            a = {k: P[d][k].values.astype(float) for k in ('tokens', 'time', 'accepted', 'examined', 'tgt_tokens', 'tgt_time')}
            est, lo, hi = bootstrap_ratio(a, lambda s: (s['tokens'] / s['time']) / (s['tgt_tokens'] / s['tgt_time']), n_boot, 1); out.append(dict(gamma=g, comparison=f'{d} vs target-only', metric='speedup_vs_target', estimate=est, ci_lo=lo, ci_hi=hi))
            est, lo, hi = bootstrap_ratio({'acc': a['accepted'], 'ex': a['examined']}, lambda s: s['acc'] / s['ex'], n_boot, 2); out.append(dict(gamma=g, comparison=d, metric='acceptance(accepted/examined)', estimate=est, ci_lo=lo, ci_hi=hi))
        pairs = [(f'{m}_{s}', 'original') for s in seeds for m in ('off', 'on')] + [(f'on_{s}', f'off_{s}') for s in seeds]
        for A, B in pairs:
            if A not in P or B not in P: continue
            arr = {'at': P[A].tokens.values.astype(float), 'am': P[A].time.values, 'bt': P[B].tokens.values.astype(float), 'bm': P[B].time.values,
                   'aa': P[A].accepted.values.astype(float), 'ae': P[A].examined.values.astype(float), 'ba': P[B].accepted.values.astype(float), 'be': P[B].examined.values.astype(float)}
            est, lo, hi = bootstrap_ratio(arr, lambda s: (s['at'] / s['am']) / (s['bt'] / s['bm']), n_boot, 3); out.append(dict(gamma=g, comparison=f'{A} vs {B}', metric='tokens/sec ratio', estimate=est, ci_lo=lo, ci_hi=hi))
            est, lo, hi = bootstrap_ratio(arr, lambda s: s['aa'] / s['ae'] - s['ba'] / s['be'], n_boot, 4); out.append(dict(gamma=g, comparison=f'{A} vs {B}', metric='acceptance diff', estimate=est, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(out)


def build_table4(df, names, gammas, cps, mem, boot):
    rows = []
    for g in gammas:
        s = df[df.gamma == g]; cp = cps[g]
        rows.append(dict(config='Target-Only', draft='target', gamma=g, tokens_per_s=s.tgt_tokens.sum() / s.tgt_time.sum(), latency_s=s.tgt_time.mean(), out_tokens=s.tgt_tokens.mean(),
                         target_passes_per_tok=1.0, draft_passes_per_tok=0.0, peak_mem_gb=mem.get('target', np.nan), S_measured=1.0))
        for d in names:
            x = s[s.draft == d]; alpha = x.accepted.sum() / x.examined.sum(); sm = (x.tokens.sum() / x.time.sum()) / (x.tgt_tokens.sum() / x.tgt_time.sum())
            b = boot[(boot.gamma == g) & (boot.comparison == f'{d} vs target-only')].iloc[0]; ba = boot[(boot.gamma == g) & (boot.comparison == d) & (boot.metric.str.startswith('acc'))].iloc[0]
            be = break_even_alpha(cp['c'], cp['v'], g)
            rows.append(dict(config=draft_label(d), draft=d, gamma=g, accepted_per_examined=alpha, accepted_per_proposed=x.accepted.sum() / max(1, x.proposed.sum()), mean_accepted_len=x.accepted.sum() / x.rounds.sum(),
                             target_passes_per_tok=x.target_passes.sum() / x.tokens.sum(), draft_passes_per_tok=x.draft_passes.sum() / x.tokens.sum(), tokens_per_s=x.tokens.sum() / x.time.sum(), latency_s=x.time.mean(),
                             out_tokens=x.tokens.mean(), eos_rate=x.eos.mean(), trunc_rate=x.truncated.mean(), peak_mem_gb=mem.get(f'{d}_g{g}', np.nan), c=cp['c'], v_gamma=cp['v'], S_hat=s_hat(alpha, cp['c'], cp['v'], g),
                             S_measured=sm, S_ci_lo=b.ci_lo, S_ci_hi=b.ci_hi, alpha_ci_lo=ba.ci_lo, alpha_ci_hi=ba.ci_hi, break_even_alpha=('none' if be is None else be)))
    return pd.DataFrame(rows)


# ============================================================================= memory probe
@torch.no_grad()
def memory_probe(cfg, tok, eos_ids, prompts, names):
    """Peak allocated GPU memory with ONLY the target (+ that one draft) resident, so memory is attributable to the condition."""
    dev = cfg.device; ids = [torch.tensor([build_prompt_ids(tok, p['text'])], device=dev) for p in prompts[:4]]; mem = {}
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t = load_lm(TEACHER_NAME, dev)
    for x in ids: target_only_generate(t, x, cfg.new_tokens, torch.Generator(device=dev).manual_seed(0), eos_ids)
    mem['target'] = torch.cuda.max_memory_allocated() / 2**30
    for d in names:
        dm = load_drafts(cfg, [d])[d]
        for g in cfg.gammas:
            torch.cuda.reset_peak_memory_stats(); dec = SpecDecoder(t, dm, eos_ids, cfg.temperature)
            for x in ids: dec.generate(x, cfg.new_tokens, g, torch.Generator(device=dev).manual_seed(0))
            mem[f'{d}_g{g}'] = torch.cuda.max_memory_allocated() / 2**30
        del dm; torch.cuda.empty_cache()
    del t; torch.cuda.empty_cache(); return mem


# ============================================================================= step 2
def step2_baseline(cfg: Cfg):
    tok = load_tok(); eos_ids = get_eos_ids(tok); tp = load_test_prompts(cfg); target = load_lm(TEACHER_NAME, cfg.device); draft = load_lm(STUDENT_NAME, cfg.device)
    sweep = isolated_sweep(cfg, dict(target=target, draft=draft)); sweep.to_csv(cfg.raw / 'isolated_sweep.csv', index=False)
    cps = {g: cost_params(sweep, g) for g in cfg.gammas}; write_json(cfg.raw / 'cost_params.json', cps)
    df = run_conditions(cfg, tok, target, dict(original=draft), tp, cfg.gammas, cfg.reps, eos_ids, cfg.new_tokens, label='baseline'); df.to_csv(cfg.raw / 'baseline_runs.csv', index=False)
    summ = {}
    for g in cfg.gammas:
        s = df[df.gamma == g]; summ[g] = dict(acc_per_examined=float(s.accepted.sum() / s.examined.sum()), S_measured=float((s.tokens.sum() / s.time.sum()) / (s.tgt_tokens.sum() / s.tgt_time.sum())),
                                              S_hat=s_hat(float(s.accepted.sum() / s.examined.sum()), cps[g]['c'], cps[g]['v'], g), **cps[g])
    write_json(cfg.raw / 'baseline_summary.json', summ); print('[step2]', json.dumps(summ, indent=1)); return df


def _load_cps(cfg):
    p = cfg.raw / 'cost_params.json'
    if not p.exists(): step2_baseline(cfg)
    return {int(k): v for k, v in json.load(open(p)).items()}


# ============================================================================= step 6
def step6_main(cfg: Cfg):
    tok = load_tok(); eos_ids = get_eos_ids(tok); tp = load_test_prompts(cfg); names = draft_names(cfg); cps = _load_cps(cfg)
    target = load_lm(TEACHER_NAME, cfg.device); drafts = load_drafts(cfg)
    df = run_conditions(cfg, tok, target, drafts, tp, cfg.gammas, cfg.reps, eos_ids, cfg.new_tokens, label='main'); df.to_csv(cfg.raw / 'spec_runs.csv', index=False)
    dec = run_conditions(cfg, tok, target, drafts, tp, cfg.gammas, 1, eos_ids, cfg.new_tokens, timed=True, with_target=False, label='decomp'); dec.to_csv(cfg.raw / 'decomp.csv', index=False)
    del target, drafts; torch.cuda.empty_cache()
    mem = memory_probe(cfg, tok, eos_ids, tp, names); pd.Series(mem).rename('peak_alloc_gb').to_csv(cfg.raw / 'memory.csv')
    boot = bootstrap_table(df, names, cfg.gammas, cfg.n_bootstrap); boot.to_csv(cfg.raw / 'bootstrap.csv', index=False)
    t4 = build_table4(df, names, cfg.gammas, cps, mem, boot); t4.to_csv(cfg.raw / 'table4.csv', index=False); print(t4.round(3).to_string()); return t4


# ============================================================================= step 7 helpers
_NUM = re.compile(r'-?\d[\d,]*\.?\d*')


def _to_float(s):
    try: return float(s.replace(',', '').rstrip('.'))
    except Exception: return None


def extract_math(text):
    m = re.search(r'####\s*(-?[\d,]*\.?\d+)', text)
    if m: return _to_float(m.group(1))
    b = re.findall(r'\\boxed\{([^}]*)\}', text)
    if b:
        n = _NUM.findall(b[-1])
        if n: return _to_float(n[-1])
    n = _NUM.findall(text); return _to_float(n[-1]) if n else None


def gold_math(ans): return _to_float(ans.split('####')[-1].strip())


@torch.no_grad()
def standalone_generate(cfg, model, tok, prompts, cap, eos_ids, seed):
    dev = cfg.device; outs = []; texts = [tok.apply_chat_template([{'role': 'user', 'content': p['text']}], tokenize=False, add_generation_prompt=True) for p in prompts]
    for b in range(0, len(texts), cfg.quality_batch):
        enc = tok(texts[b:b + cfg.quality_batch], return_tensors='pt', padding=True, add_special_tokens=False).to(dev); torch.manual_seed(seed + b); torch.cuda.manual_seed_all(seed + b)
        g = model.generate(**enc, max_new_tokens=cap, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
        for row in g[:, enc.input_ids.shape[1]:].tolist():
            e = next((i for i, t in enumerate(row) if t in eos_ids), None); ids = row[:e + 1] if e is not None else row; outs.append((ids, 'eos' if e is not None else 'length'))
    return outs


def standalone_quality(cfg, tok, eos_ids, tp, names):
    rows, items = [], []; math = [p for p in tp if p['domain'] == 'math']; short = [p for p in tp if p['domain'] != 'math']
    for n in names:
        m = load_drafts(cfg, [n])[n]
        for dom, ps, cap in (('math', math, cfg.quality_math_cap), ('short', short, cfg.quality_short_cap)):
            if not ps: continue
            outs = standalone_generate(cfg, m, tok, ps, cap, eos_ids, 777); stat = dict(n=len(ps), correct=0, extractable=0, truncated=0, format_ok=0)
            for p, (ids, term) in zip(ps, outs):
                text = tok.decode(ids, skip_special_tokens=True); trunc = term == 'length'; stat['truncated'] += int(trunc)
                if dom == 'math':
                    pred = extract_math(text); ok = pred is not None and abs(pred - gold_math(p['gold'])) < 1e-6; stat['extractable'] += int(pred is not None); stat['correct'] += int(ok); stat['format_ok'] += int('####' in text or '\\boxed' in text)
                else:
                    t = text.strip().strip('"\'`').rstrip('.').strip(); ok = t == p['gold'].strip(); fmt = len(t.split()) == 1 and not trunc
                    stat['extractable'] += int(len(t) > 0); stat['correct'] += int(ok); stat['format_ok'] += int(fmt)
                items.append(dict(draft=n, domain=p['domain'], id=p['id'], correct=bool(ok), truncated=trunc, text=text[:300]))
            rows.append(dict(draft=n, workload=dom, cap=cap, **stat, accuracy=stat['correct'] / stat['n'], trunc_rate=stat['truncated'] / stat['n']))
        del m; torch.cuda.empty_cache()
    return pd.DataFrame(rows), items


def eos_ignored_diagnostic(cfg, tok, eos_ids, tp, names, main_df):
    sel = [p for p in tp if p['domain'] == 'math'][:cfg.n_eos_ignored]; keep = [n for n in ('original', f'off_{cfg.seeds[0]}', f'on_{cfg.seeds[0]}') if n in names]
    target = load_lm(TEACHER_NAME, cfg.device); drafts = load_drafts(cfg, keep)
    ign = run_conditions(cfg, tok, target, drafts, sel, (4,), cfg.reps, eos_ids, 64, ignore_eos=True, label='eos_ignored'); del target, drafts; torch.cuda.empty_cache(); rows = []
    sel_ids = {p['id'] for p in sel}; aware = main_df[(main_df.gamma == 4) & main_df.prompt_id.isin(sel_ids) & main_df.draft.isin(keep)]
    for mode, d in (('eos_ignored', ign), ('eos_aware', aware)):
        rows.append(dict(mode=mode, config='Target-Only', tokens_per_s=d.tgt_tokens.sum() / d.tgt_time.sum(), mean_tokens=d.tgt_tokens.mean(), eos_rate=d.tgt_eos.mean(), trunc_rate=float((d.tgt_tokens >= 64).mean()), S_measured=1.0))
        for n in keep:
            x = d[d.draft == n]; rows.append(dict(mode=mode, config=draft_label(n), tokens_per_s=x.tokens.sum() / x.time.sum(), mean_tokens=x.tokens.mean(), eos_rate=x.eos.mean(), trunc_rate=x.truncated.mean(),
                                                  acc_per_examined=x.accepted.sum() / x.examined.sum(), target_passes_per_tok=x.target_passes.sum() / x.tokens.sum(), S_measured=(x.tokens.sum() / x.time.sum()) / (x.tgt_tokens.sum() / x.tgt_time.sum())))
    return pd.DataFrame(rows)


def unmerged_overhead(cfg, tok, eos_ids, tp):
    name = f'off_{cfg.seeds[0]}'; ad = cfg.ckpt_dir / name / 'adapter.pt'
    if not ad.exists(): return pd.DataFrame()
    sel = tp[:cfg.n_unmerged] if len(tp) <= cfg.n_unmerged else [tp[i] for i in np.linspace(0, len(tp) - 1, cfg.n_unmerged).astype(int)]
    target = load_lm(TEACHER_NAME, cfg.device); merged = load_drafts(cfg, [name])[name]; un = load_lm(STUDENT_NAME, cfg.device); inject_lora(un, cfg.lora_r, cfg.lora_alpha, cfg.lora_targets, cfg.seeds[0]); load_lora_state(un, torch.load(ad))
    rows = []; sweep = isolated_sweep(cfg, dict(merged=merged, unmerged=un))
    for var, m in (('merged', merged), ('unmerged', un)):
        df = run_conditions(cfg, tok, target, {name: m}, sel, (4,), 1, eos_ids, cfg.new_tokens, timed=True, with_target=False, label=f'unmerged_{var}', verbose=False)
        ctx = int(min(sweep.ctx.unique(), key=lambda c: abs(c - 256))); iso = float(sweep[(sweep.model == var) & (sweep.ctx == ctx) & (sweep.kind == 'step')].ms.iloc[0])
        rows.append(dict(variant=var, n_prompts=len(sel), draft_ms_per_pass=1e3 * df.t_draft.sum() / df.k_sum.sum(), isolated_step_ms=iso, tokens_per_s=df.tokens.sum() / df.time.sum(), acc_per_examined=df.accepted.sum() / df.examined.sum()))
    out = pd.DataFrame(rows); chk = json.load(open(cfg.ckpt_dir / name / 'cost.json'))['merge_check']
    for k, v in chk.items(): out[f'merge_{k}'] = v
    del target, merged, un; torch.cuda.empty_cache(); return out


def workload_tables(df, names, gammas):
    rows = []
    for g in gammas:
        for dom in ['math', 'familiar', 'shifted', 'all']:
            s = df[(df.gamma == g) & ((df.domain == dom) | (dom == 'all'))]
            for d in names:
                x = s[s.draft == d]
                if len(x): rows.append(dict(by='domain', group=dom, gamma=g, draft=d, n_runs=len(x), acc_per_examined=x.accepted.sum() / x.examined.sum(), mean_accepted_len=x.accepted.sum() / x.rounds.sum(),
                                            target_passes_per_tok=x.target_passes.sum() / x.tokens.sum(), tokens_per_s=x.tokens.sum() / x.time.sum(), S_measured=(x.tokens.sum() / x.time.sum()) / (x.tgt_tokens.sum() / x.tgt_time.sum()), eos_rate=x.eos.mean()))
        bins = pd.cut(df[df.gamma == g].tokens, [0, 16, 32, 63, 64], labels=['1-16', '17-32', '33-63', '64(cap)'])
        for b in bins.cat.categories:
            for d in names:
                x = df[(df.gamma == g) & (df.draft == d) & (bins.reindex(df.index) == b)]
                if len(x): rows.append(dict(by='output_length', group=b, gamma=g, draft=d, n_runs=len(x), acc_per_examined=x.accepted.sum() / x.examined.sum(), mean_accepted_len=x.accepted.sum() / x.rounds.sum(),
                                            target_passes_per_tok=x.target_passes.sum() / x.tokens.sum(), tokens_per_s=x.tokens.sum() / x.time.sum(), S_measured=(x.tokens.sum() / x.time.sum()) / (x.tgt_tokens.sum() / x.tgt_time.sum()), eos_rate=x.eos.mean()))
    return pd.DataFrame(rows)


def amortization(cfg, df, names):
    """Deployment break-even: requests N such that upfront distillation cost is repaid by per-request savings (None => never)."""
    rows = []
    for g in cfg.gammas:
        s = df[df.gamma == g]; t_orig = s[s.draft == 'original'].time.mean()
        for n in names:
            if n == 'original': continue
            cost = json.load(open(cfg.ckpt_dir / n / 'cost.json')); x = s[s.draft == n]; t_s, t_t = x.time.mean(), x.tgt_time.mean(); up = cost['total_upfront_s']
            sv_o, sv_t = t_orig - t_s, t_t - t_s
            rows.append(dict(draft=n, gamma=g, upfront_s=up, time_target=t_t, time_original=t_orig, time_spec=t_s, saving_vs_original_s=sv_o, saving_vs_target_s=sv_t,
                             N_break_even_vs_original=(up / sv_o if sv_o > 0 else 'none'), N_break_even_vs_target=(up / sv_t if sv_t > 0 else 'none')))
    return pd.DataFrame(rows)


@torch.no_grad()
def trace_cases(cfg, tok, eos_ids, tp, names):
    target = load_lm(TEACHER_NAME, cfg.device); drafts = load_drafts(cfg, [n for n in names if n.endswith(str(cfg.seeds[0])) or n == 'original']); out = []
    for dom in ('math', 'shifted'):
        p = next((q for q in tp if q['domain'] == dom), None)
        if p is None: continue
        ids = torch.tensor([build_prompt_ids(tok, p['text'])], device=cfg.device)
        for n, m in drafts.items():
            r = SpecDecoder(target, m, eos_ids, cfg.temperature).generate(ids, cfg.new_tokens, 4, torch.Generator(device=cfg.device).manual_seed(BENCH_SEED + 5)); pos = 0; rounds = []
            for k, rd in enumerate(r['rounds']): seg = r['tokens'][pos:pos + rd['emitted']]; pos += rd['emitted']; rounds.append(dict(round=k, proposed=rd['k'], accepted=rd['n'], rejected=rd['n'] < rd['k'], bonus=rd['bonus'], emitted_text=tok.decode(seg)))
            out.append(dict(prompt_id=p['id'], domain=dom, draft=n, gamma=4, n_tokens=len(r['tokens']), eos=r['eos_hit'], target_passes=r['target_passes'], rounds=rounds, text=tok.decode(r['tokens'])))
    del target, drafts; torch.cuda.empty_cache(); return out


# ============================================================================= step 7
def step7_analysis(cfg: Cfg):
    tok = load_tok(); eos_ids = get_eos_ids(tok); tp = load_test_prompts(cfg); names = draft_names(cfg); df = pd.read_csv(cfg.raw / 'spec_runs.csv')
    workload_tables(df, names, cfg.gammas).to_csv(cfg.raw / 'workload.csv', index=False)
    amortization(cfg, df, names).to_csv(cfg.raw / 'amortization.csv', index=False)
    q, items = standalone_quality(cfg, tok, eos_ids, tp, names); q.to_csv(cfg.raw / 'quality.csv', index=False)
    with open(cfg.raw / 'quality_items.jsonl', 'w') as f:
        for r in items: f.write(json.dumps(r) + '\n')
    eos_ignored_diagnostic(cfg, tok, eos_ids, tp, names, df).to_csv(cfg.raw / 'eos_ignored.csv', index=False)
    unmerged_overhead(cfg, tok, eos_ids, tp).to_csv(cfg.raw / 'unmerged.csv', index=False)
    write_json(cfg.raw / 'traces.json', trace_cases(cfg, tok, eos_ids, tp, names)); print('[step7] done')
