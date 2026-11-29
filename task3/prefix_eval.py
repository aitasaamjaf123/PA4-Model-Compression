"""Step 5: common-prefix distributional alignment (forward KL, reverse KL, TV, expected acceptance 1-TV, greedy agreement).

Banks
  supplied      : 'teacher', 'original_draft'                       (scripts/setup_data.py --prefix-banks)
  generated here: 'exact_spec_original_gamma4' (our exact sampler, original student, gamma=4),
                  'target_pure_sampling' (pure T=1 target control; the supplied script does not override generation_config
                  defaults such as repetition_penalty, so we log that value and keep a clean control),
                  'own_off_<seed>' / 'own_on_<seed>' (each trained student's own rollouts, producing checkpoint recorded).
All drafts are evaluated on the SAME prefix ids; a (bank, prompt) group is evaluated with one forward pass because the saved
prefixes of a group are prefixes of one sampled sequence (asserted).  Metrics are token-weighted: one record == one position.
"""
from __future__ import annotations
import gzip, json
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from scipy import stats as sps
from .config import (BANK_ORIG_DRAFT, BANK_SEED, BANK_SPEC, BANK_TARGET, BANK_TARGET_PURE, PREFIX_BANK_REL, Cfg, build_prompt_ids, get_eos_ids, load_test_prompts,
                     positions_for, pos_bin, read_jsonl, write_json)
from .distillation import draft_label, draft_names, hf_rollout, load_drafts, load_lm, load_tok
from .sampler import SpecDecoder
from .config import TEACHER_NAME


def domain3(prompt_id: str, domain: str) -> str:
    return 'math' if domain == 'math' else ('familiar' if 'familiar' in prompt_id else 'shifted')


def make_records(pid, domain, prompt, seq, which, seed, producer=None):
    out = []
    for pos in positions_for(pid, which, len(seq)):
        out.append(dict(prompt_id=pid, domain=domain, bank=which, position=pos, prompt=prompt, response_prefix_token_ids=seq[:pos - 1], source_length=len(seq),
                        source_generation_seed=seed, producer=producer))
    return out


def load_supplied_banks(cfg: Cfg, test_prompts):
    keep = {p['id'] for p in test_prompts}; path = cfg.data / PREFIX_BANK_REL
    if not path.exists(): raise FileNotFoundError(f'{path} missing: run `python scripts/setup_data.py --prefix-banks` inside atml-pa4-datasets')
    return [r for r in read_jsonl(path) if r['prompt_id'] in keep]


# ----------------------------------------------------------------------------- bank generation
@torch.no_grad()
def generate_banks(cfg: Cfg, teacher, drafts, tok, eos_ids, test_prompts):
    path = cfg.ckpt_dir / 'banks' / 'generated_banks.jsonl.gz'; path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): return read_jsonl(path)
    dev, recs = cfg.device, []; dec = SpecDecoder(teacher, drafts['original'], eos_ids, cfg.temperature); cap = cfg.bank_gen_cap
    for j, p in enumerate(test_prompts):
        ids = build_prompt_ids(tok, p['text']); x = torch.tensor([ids], device=dev); dom = 'math' if p['domain'] == 'math' else 'short'
        seed = BANK_SEED + 10007 * j + 246
        gen = torch.Generator(device=dev).manual_seed(seed); r = dec.generate(x, cap, 4, gen)
        recs += make_records(p['id'], dom, p['text'], r['tokens'], BANK_SPEC, seed, producer='exact speculative sampler, original draft, gamma=4')
        seed = BANK_SEED + 10007 * j + 777; seq, _ = hf_rollout(teacher, ids, cap, seed, eos_ids, tok.pad_token_id, dev)
        recs += make_records(p['id'], dom, p['text'], seq, BANK_TARGET_PURE, seed, producer='target HF generate, repetition_penalty=1.0')
        for m in ('off', 'on'):
            name = f'{m}_{BANK_SEED}'
            if name in drafts:
                seed = BANK_SEED + 10007 * j + (31 if m == 'off' else 32); seq, _ = hf_rollout(drafts[name], ids, cap, seed, eos_ids, tok.pad_token_id, dev)
                recs += make_records(p['id'], dom, p['text'], seq, f'own_{name}', seed, producer=f'checkpoints/{cfg.ckpt_dir.name}/{name}/merged')
    with gzip.open(path, 'wt') as f:
        for r in recs: f.write(json.dumps(r) + '\n')
    return recs


# ----------------------------------------------------------------------------- evaluation
def _group(records):
    g = defaultdict(list)
    for r in records: g[(r['bank'], r['prompt_id'])].append(r)
    return g


@torch.no_grad()
def evaluate_banks(cfg: Cfg, teacher, drafts, tok, records):
    dev = cfg.device; rows, grows = [], []
    for (bank, pid), recs in _group(records).items():
        recs = sorted(recs, key=lambda r: r['position']); pids = build_prompt_ids(tok, recs[0]['prompt'])
        longest = max((r['response_prefix_token_ids'] for r in recs), key=len)
        for r in recs: assert longest[:len(r['response_prefix_token_ids'])] == r['response_prefix_token_ids'], f'non-nested prefixes in {bank}/{pid}'
        lens = torch.tensor([len(r['response_prefix_token_ids']) for r in recs], device=dev); mmax = int(lens.max()); x = torch.tensor([pids + longest], device=dev)
        tl = teacher(input_ids=x, use_cache=False, logits_to_keep=mmax + 1).logits[0].float()      # row m == next-token dist after m response tokens
        lpt_all = torch.log_softmax(tl, -1); lpt = lpt_all[lens]; pt = lpt.exp()
        nll = float(-lpt_all[torch.arange(mmax, device=dev), torch.tensor(longest, device=dev)].mean()) if mmax > 0 else float('nan')
        ent = float(-(pt * lpt).sum(-1).mean())
        grows.append(dict(bank=bank, prompt_id=pid, domain3=domain3(pid, recs[0]['domain']), prefix_len=mmax, teacher_nll=nll, teacher_entropy=ent, source_length=recs[0]['source_length']))
        for dn, dm in drafts.items():
            lq = torch.log_softmax(dm(input_ids=x, use_cache=False, logits_to_keep=mmax + 1).logits[0].float()[lens], -1); q = lq.exp()
            fkl = (pt * (lpt - lq)).sum(-1); rkl = (q * (lq - lpt)).sum(-1); tv = 0.5 * (pt - q).abs().sum(-1); gr = (pt.argmax(-1) == q.argmax(-1))
            for a, r in enumerate(recs):
                rows.append(dict(bank=bank, prompt_id=pid, domain3=domain3(pid, r['domain']), position=r['position'], bin=pos_bin(r['position']), draft=dn,
                                 fkl=float(fkl[a]), rkl=float(rkl[a]), tv=float(tv[a]), exp_acc=1.0 - float(tv[a]), greedy=float(gr[a])))
    return pd.DataFrame(rows), pd.DataFrame(grows)


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x, float); b = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def consistency_check(g: pd.DataFrame, n_boot=2000):
    """Target-prefix-law consistency: at matched prompts, banks drawn from the same law must agree in teacher NLL / entropy / length.
    (target vs exact-spec), (pure target vs exact-spec), (supplied vs pure target) should be ~0; (original_draft vs spec) is a contrast."""
    out = []
    for a, b in [(BANK_TARGET, BANK_SPEC), (BANK_TARGET_PURE, BANK_SPEC), (BANK_TARGET, BANK_TARGET_PURE), (BANK_ORIG_DRAFT, BANK_SPEC)]:
        A = g[g.bank == a].set_index('prompt_id'); B = g[g.bank == b].set_index('prompt_id'); ids = sorted(set(A.index) & set(B.index))
        for m in ('teacher_nll', 'teacher_entropy', 'source_length'):
            d = (A.loc[ids, m] - B.loc[ids, m]).dropna().values
            if len(d) < 3: continue
            lo, hi = boot_ci(d, n_boot); w = float(sps.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            out.append(dict(bank_a=a, bank_b=b, metric=m, n_prompts=len(d), mean_diff=float(d.mean()), ci_lo=lo, ci_hi=hi, wilcoxon_p=w, consistent=bool(lo <= 0 <= hi)))
    return out


@torch.no_grad()
def disagreement_examples(cfg, teacher, drafts, tok, rows: pd.DataFrame, records, k=6):
    """k aligned prefix-level disagreements: same prefix, largest |TV(off) - TV(on)| on the supplied target bank, spread over domains."""
    if f'off_{BANK_SEED}' not in drafts or f'on_{BANK_SEED}' not in drafts: return []
    d = rows[(rows.bank == BANK_TARGET) & rows.draft.isin([f'off_{BANK_SEED}', f'on_{BANK_SEED}'])].pivot_table(index=['prompt_id', 'position', 'domain3'], columns='draft', values='tv').reset_index()
    d['gap'] = (d[f'off_{BANK_SEED}'] - d[f'on_{BANK_SEED}']).abs(); d = d.sort_values('gap', ascending=False); picks, per = [], defaultdict(int)
    for _, r in d.iterrows():
        if per[r.domain3] < 2 and all(r.prompt_id != p['prompt_id'] for p in picks): picks.append(r); per[r.domain3] += 1
        if len(picks) >= k: break
    out = []
    for r in picks:
        rec = next(x for x in records if x['prompt_id'] == r.prompt_id and x['bank'] == BANK_TARGET and x['position'] == r.position)
        ids = build_prompt_ids(tok, rec['prompt']) + rec['response_prefix_token_ids']; x = torch.tensor([ids], device=cfg.device)
        def top(m):
            p = torch.softmax(m(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float(), -1); v, i = p.topk(3)
            return [(tok.decode([int(a)]), round(float(b), 4)) for a, b in zip(i, v)]
        out.append(dict(prompt_id=r.prompt_id, domain=r.domain3, position=int(r.position), prefix_tail=tok.decode(rec['response_prefix_token_ids'][-60:]), tv_off=float(r[f'off_{BANK_SEED}']),
                        tv_on=float(r[f'on_{BANK_SEED}']), top3_teacher=top(teacher), **{f'top3_{n}': top(m) for n, m in drafts.items()}))
    return out


def run_prefix_eval(cfg: Cfg):
    tok = load_tok(); eos_ids = get_eos_ids(tok); tp = load_test_prompts(cfg); teacher = load_lm(TEACHER_NAME, cfg.device); drafts = load_drafts(cfg)
    sup = load_supplied_banks(cfg, tp); gen = generate_banks(cfg, teacher, drafts, tok, eos_ids, tp); records = sup + gen
    rows, grows = evaluate_banks(cfg, teacher, drafts, tok, records)
    rows.to_csv(cfg.raw / 'prefix_rows.csv.gz', index=False); grows.to_csv(cfg.raw / 'prefix_groups.csv', index=False)
    write_json(cfg.raw / 'consistency.json', consistency_check(grows, cfg.n_bootstrap))
    write_json(cfg.raw / 'disagreements.json', disagreement_examples(cfg, teacher, drafts, tok, rows, records))
    write_json(cfg.raw / 'bank_meta.json', dict(banks=sorted(rows.bank.unique()), n_records={b: int((rows[rows.draft == 'original'].bank == b).sum()) for b in rows.bank.unique()},
                                                  teacher_generation_config=teacher.generation_config.to_dict()))
    print('[prefix] banks:', sorted(rows.bank.unique()), 'rows:', len(rows)); del teacher, drafts; torch.cuda.empty_cache()
    return rows
