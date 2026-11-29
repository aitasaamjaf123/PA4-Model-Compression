"""Off-policy and on-policy forward-KL LoRA distillation (Steps 3 and 4).

Both methods share: prompt schedule (seeded round-robin), loss, optimizer, mixed precision, update rule and quota accounting.
Only the source of the supervised response prefixes differs:
  off-policy : frozen teacher rollouts (pool prepared once, cost charged to every off-policy run)
  on-policy  : fresh rollouts from the *current* student (no gradient through generation)
Loss: exact full-vocabulary KL(p_T || q_phi) per supervised response prefix, FP32, normalised by supervised tokens per update.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F
from .config import (Cfg, STUDENT_NAME, TEACHER_NAME, build_prompt_ids, get_eos_ids, load_test_prompts, load_train_prompts, round_robin, sync_now, write_json)
from .lora_utils import (count_params, inject_lora, load_lora_state, lora_parameters, lora_state, merge_state_into_base, merged_vs_unmerged_diff)


# ----------------------------------------------------------------------------- loading / rollout helpers
def load_tok(name=TEACHER_NAME):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name); tok.padding_side = 'left'; return tok


def load_lm(name, device='cuda', dtype=torch.float16):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation='sdpa').to(device).eval()


def load_merged(path, device='cuda'):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=torch.float16, attn_implementation='sdpa').to(device).eval()


@torch.no_grad()
def hf_rollout(model, prompt_ids, cap, seed, eos_ids, pad_id, device='cuda'):
    """Pure T=1, top-p=1 sampling (top_k=0 and repetition_penalty=1.0 explicitly override generation_config defaults)."""
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    x = torch.tensor([prompt_ids], device=device)
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=cap, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                         repetition_penalty=1.0, eos_token_id=eos_ids, pad_token_id=pad_id)
    resp = out[0, x.shape[1]:].tolist(); return resp, ('eos' if resp and resp[-1] in eos_ids else 'length')


def rollout_seed(cfg: Cfg, cat: str, i: int) -> int:
    return cfg.schedule_seed * 10_000 + i + (0 if cat == 'math' else 5_000)


class Stream:
    """Deterministic round-robin over a seeded permutation; reuses prompts after exhausting the category."""
    def __init__(self, n, seed): self.perm, self.i = round_robin(n, seed), 0
    def next(self):
        v = self.perm[self.i % len(self.perm)]; self.i += 1; return v, self.i - 1


def forward_kl_sum(t_logits, s_logits):
    """sum over positions of KL(p_T || q) over the full vocabulary, FP32."""
    lt = F.log_softmax(t_logits.float(), -1); ls = F.log_softmax(s_logits.float(), -1)
    return (lt.exp() * (lt - ls)).sum()


def quotas_caps(cfg: Cfg):
    return dict(math=cfg.math_quota, short=cfg.short_quota), dict(math=cfg.math_cap, short=cfg.short_cap)


def next_category(consumed, quotas):
    """Interleave categories so that consumed/quota stays balanced (deterministic, identical for both methods)."""
    return min((k for k in quotas if consumed[k] < quotas[k]), key=lambda k: consumed[k] / quotas[k])


# ----------------------------------------------------------------------------- Step 3a: frozen teacher pool
def prepare_teacher_pool(cfg: Cfg, teacher, tok, train_prompts, eos_ids):
    path = cfg.ckpt_dir / 'teacher_pool.jsonl'; meta_path = cfg.ckpt_dir / 'teacher_pool_meta.json'
    if path.exists() and meta_path.exists():
        pool = {'math': [], 'short': []}
        for l in open(path): r = json.loads(l); pool[r['category']].append(r)
        return pool, json.load(open(meta_path))
    quotas, caps = quotas_caps(cfg); pool = {'math': [], 'short': []}; t_gen = 0.0
    for cat in ('math', 'short'):
        stream, cum = Stream(len(train_prompts[cat]), cfg.schedule_seed), 0
        while cum < quotas[cat]:
            pidx, i = stream.next(); pr = train_prompts[cat][pidx]; seed = rollout_seed(cfg, cat, i)
            t0 = sync_now(); resp, term = hf_rollout(teacher, build_prompt_ids(tok, pr['text']), caps[cat], seed, eos_ids, tok.pad_token_id, cfg.device); t_gen += sync_now() - t0
            pool[cat].append(dict(category=cat, index=i, prompt_idx=pidx, source_id=pr['id'], rollout_seed=seed, response_ids=resp, termination=term, n_tokens=len(resp))); cum += len(resp)
    with open(path, 'w') as f:
        for cat in pool:
            for r in pool[cat]: f.write(json.dumps(r) + '\n')
    meta = dict(teacher_generation_s=t_gen, n_math=len(pool['math']), n_short=len(pool['short']), tokens_math=sum(r['n_tokens'] for r in pool['math']),
                tokens_short=sum(r['n_tokens'] for r in pool['short']), temperature=1.0, top_p=1.0, caps=caps)
    write_json(meta_path, meta); return pool, meta


# ----------------------------------------------------------------------------- Steps 3b / 4: training
def train_student(cfg: Cfg, method: str, seed: int, teacher, tok, train_prompts, eos_ids, pool=None, pool_meta=None):
    assert method in ('off', 'on'); dev = cfg.device; run_dir = cfg.ckpt_dir / f'{method}_{seed}'; run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / 'cost.json').exists() and (run_dir / 'merged').exists():
        print(f'[distill] {method}_{seed}: found finished run, skipping'); return json.load(open(run_dir / 'cost.json'))
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.manual_seed(seed)
    student = load_lm(STUDENT_NAME, dev); inject_lora(student, cfg.lora_r, cfg.lora_alpha, cfg.lora_targets, seed)   # same seed => identical init for off/on
    counts = count_params(student); params = lora_parameters(student)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay); scaler = torch.amp.GradScaler('cuda')
    quotas, caps = quotas_caps(cfg); consumed = {k: 0 for k in quotas}; NOM = cfg.update_tokens
    streams = {k: Stream(len(train_prompts[k]), cfg.schedule_seed) for k in quotas}; ptr = {k: 0 for k in quotas}
    T = dict(teacher_generation=(pool_meta or {}).get('teacher_generation_s', 0.0) if method == 'off' else 0.0, student_rollout=0.0, teacher_scoring=0.0, student_fwd_bwd_opt=0.0)
    updates, pres = [], []; win_tok = 0; win_kl = 0.0; skipped = 0; trunc_n = 0; wall0 = sync_now()
    while any(consumed[k] < quotas[k] for k in quotas):
        cat = next_category(consumed, quotas); pidx, i = streams[cat].next(); pr = train_prompts[cat][pidx]; prompt_ids = build_prompt_ids(tok, pr['text'])
        if method == 'off':
            it = pool[cat][ptr[cat]]; ptr[cat] += 1; assert it['source_id'] == pr['id'] and it['index'] == i, 'pool/schedule misalignment'
            resp, term, rseed = it['response_ids'], it['termination'], it['rollout_seed']
        else:
            rseed = rollout_seed(cfg, cat, i) + 7919 * (seed - cfg.schedule_seed + 1); t0 = sync_now()
            resp, term = hf_rollout(student, prompt_ids, caps[cat], rseed, eos_ids, tok.pad_token_id, dev); T['student_rollout'] += sync_now() - t0
        n = min(len(resp), quotas[cat] - consumed[cat]); trunc = n < len(resp); trunc_n += int(trunc)    # score only the permitted prefix
        Lp = len(prompt_ids); ids = torch.tensor([prompt_ids + resp[:n]], device=dev)
        t0 = sync_now()
        with torch.no_grad(): tl = teacher(input_ids=ids, use_cache=False, logits_to_keep=n + 1).logits[0, :n]
        T['teacher_scoring'] += sync_now() - t0; t0 = sync_now()
        with torch.autocast('cuda', dtype=torch.float16): sl = student(input_ids=ids, use_cache=False, logits_to_keep=n + 1).logits[0, :n]
        kl = forward_kl_sum(tl, sl); scaler.scale(kl / NOM).backward(); win_kl += kl.item(); win_tok += n; consumed[cat] += n
        pres.append(dict(category=cat, source_id=pr['id'], rollout_seed=rseed, response_token_ids=resp, termination=term, scored_tokens=n, truncated=trunc, stream_index=i))
        done = all(consumed[k] >= quotas[k] for k in quotas)
        if win_tok >= NOM or done:
            scaler.unscale_(opt)
            for p in params:
                if p.grad is not None: p.grad.mul_(NOM / win_tok)       # equals normalising the summed KL by supervised tokens in this update
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); before = scaler.get_scale(); scaler.step(opt); scaler.update()
            skip = scaler.get_scale() < before; skipped += int(skip); opt.zero_grad(set_to_none=True)
            updates.append(dict(update=len(updates) + 1, tokens=sum(consumed.values()), tokens_math=consumed['math'], tokens_short=consumed['short'], loss=win_kl / win_tok,
                                lr=opt.param_groups[0]['lr'], grad_norm=gn, skipped=int(skip), window_tokens=win_tok, wall_s=sync_now() - wall0)); win_tok = 0; win_kl = 0.0
        T['student_fwd_bwd_opt'] += sync_now() - t0
    wall = sync_now() - wall0; peak = torch.cuda.max_memory_allocated() / 2**30
    state = lora_state(student); torch.save(state, run_dir / 'adapter.pt')
    # ---- adapter merge into a fresh FP16 backbone + numerical check against the unmerged LoRA model
    fresh = load_lm(STUDENT_NAME, dev); t_merge = merge_state_into_base(fresh, state, cfg.lora_r, cfg.lora_alpha)
    chk = [build_prompt_ids(tok, p['text']) for p in load_test_prompts(cfg)[:4]]; merge_chk = merged_vs_unmerged_diff(student, fresh, chk, atol=cfg.merge_atol, rtol=cfg.merge_atol)
    t0 = time.perf_counter(); fresh.save_pretrained(run_dir / 'merged', safe_serialization=True); save_s = time.perf_counter() - t0
    del fresh, student; torch.cuda.empty_cache()
    pd.DataFrame(updates).to_csv(run_dir / 'train_updates.csv', index=False)
    with open(run_dir / 'presentations.jsonl', 'w') as f:
        for r in pres: f.write(json.dumps(r) + '\n')
    cost = dict(method=method, seed=seed, params=counts, consumed=consumed, n_updates=len(updates), skipped_updates=skipped, n_presentations=len(pres), n_truncated_rollouts=trunc_n,
                time=T, merge_s=t_merge, merged_save_s=save_s, train_wall_s=wall, peak_vram_gb=peak, merge_check=merge_chk,
                mean_resp_len=sum(len(r['response_token_ids']) for r in pres) / max(1, len(pres)), eos_terminations=sum(r['termination'] == 'eos' for r in pres),
                total_upfront_s=T['teacher_generation'] + T['student_rollout'] + T['teacher_scoring'] + T['student_fwd_bwd_opt'] + t_merge)
    write_json(run_dir / 'cost.json', cost); (cfg.raw / 'distill').mkdir(parents=True, exist_ok=True)
    write_json(cfg.raw / 'distill' / f'{method}_{seed}_cost.json', cost); pd.DataFrame(updates).to_csv(cfg.raw / 'distill' / f'{method}_{seed}_updates.csv', index=False)
    print(f'[distill] {method}_{seed}: {len(updates)} updates, skipped={skipped}, wall={wall:.1f}s, merge_max_diff={merge_chk["max_abs_logit_diff"]:.4g}')
    return cost


def run_distillation(cfg: Cfg, method: str):
    """Entry point for Step 3 (method='off') or Step 4 (method='on') over all configured seeds."""
    tok = load_tok(); eos_ids = get_eos_ids(tok); tp = load_train_prompts(cfg); teacher = load_lm(TEACHER_NAME, cfg.device); pool = meta = None
    if method == 'off':
        pool, meta = prepare_teacher_pool(cfg, teacher, tok, tp, eos_ids); write_json(cfg.raw / 'distill' / 'teacher_pool_meta.json', meta)
    out = [train_student(cfg, method, s, teacher, tok, tp, eos_ids, pool, meta) for s in cfg.seeds]
    del teacher; torch.cuda.empty_cache(); return out


# ----------------------------------------------------------------------------- shared draft registry
def draft_names(cfg: Cfg):
    return ['original'] + [f'{m}_{s}' for m in ('off', 'on') for s in cfg.seeds]


def draft_label(name: str) -> str:
    if name == 'original': return 'Original 0.5B'
    m, s = name.split('_'); return f'{"Off-Policy" if m == "off" else "On-Policy"} ({s})'


def load_drafts(cfg: Cfg, names=None):
    """All drafts as *merged* FP16 Qwen2ForCausalLM (identical execution path to the base model)."""
    out = {}
    for n in (names or draft_names(cfg)):
        out[n] = load_lm(STUDENT_NAME, cfg.device) if n == 'original' else load_merged(cfg.ckpt_dir / n / 'merged', cfg.device)
    return out
