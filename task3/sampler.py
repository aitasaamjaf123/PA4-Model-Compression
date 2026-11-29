"""Exact speculative sampling (Leviathan et al. 2023) with explicit KV-cache rollback / advancement.

Contents
  * numpy Markov toy + Pearson chi-square gates (Gate 1A)       -- no torch needed
  * ``accept_reject_torch``  : single-verification accept / positive-residual / bonus logic
  * ``SpecDecoder``          : batch-1 speculative decoder, caches always equal the committed prefix minus the newest token
  * ``target_only_generate`` : matched target-only sampler (same cache style, same RNG type) for timing references
  * ``run_gate1b``           : edge-case and cache-equivalence tests on the real models (Gate 1B)

Cache invariant (both models): before every round, cache length == len(prompt) + len(out) - 1; the newest committed
token ``last`` has NOT been fed yet.  A round proposes k = min(gamma, remaining-1) tokens, verifies [last, x_1..x_k]
with one target pass, commits x_1..x_n plus one residual/bonus token y, then crops the target cache to c0+1+n and
crops (n<k) or advances (n==k, one extra draft pass) the draft cache to the same length.
"""
from __future__ import annotations
import itertools, time
import numpy as np
from scipy import stats as sps

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # sandbox without torch: toy tests still import
    torch = None; F = None

_no_grad = torch.no_grad if torch is not None else (lambda: (lambda f: f))

# ===================================================================== numpy Markov toy (Gate 1A)
START = 3


def make_markov_toy():
    """Non-uniform target P and mismatched draft Q: 4 rows (3 symbols + start state) x 3 next-symbol probabilities."""
    P = np.array([[0.55, 0.30, 0.15], [0.10, 0.60, 0.30], [0.35, 0.15, 0.50], [0.50, 0.25, 0.25]])
    Q = np.array([[0.20, 0.30, 0.50], [0.45, 0.20, 0.35], [0.15, 0.55, 0.30], [0.25, 0.40, 0.35]])
    return P, Q


def sample_cat(p, u):
    return int(min(np.searchsorted(np.cumsum(p), u, side='right'), len(p) - 1))


def accept_reject_np(xs, qs, ps, rng, residual=True):
    """xs: k proposals; qs: k draft dists; ps: k+1 target dists. Returns (n_accepted, emitted_token, bonus_flag)."""
    for j, x in enumerate(xs):
        if rng.random() < min(1.0, ps[j][x] / qs[j][x]): continue
        if residual:
            r = np.maximum(ps[j] - qs[j], 0.0); s = r.sum(); d = r / s if s > 1e-12 else ps[j]
        else:
            d = ps[j]   # deliberately WRONG negative control
        return j, sample_cat(d, rng.random()), False
    return len(xs), sample_cat(ps[len(xs)], rng.random()), True


def toy_spec_generate(P, Q, length, gamma, rng, residual=True, eos=None, stat=None):
    out, last = [], START
    while len(out) < length:
        k = min(gamma, length - len(out) - 1)
        xs, qs, s = [], [], last
        for _ in range(k):
            q = Q[s]; x = sample_cat(q, rng.random()); xs.append(x); qs.append(q); s = x
        ps = [P[c] for c in [last] + xs]
        n, y, bonus = accept_reject_np(xs, qs, ps, rng, residual)
        if stat is not None:
            stat['rounds'] += 1; stat['zero_acc'] += int(k > 0 and n == 0); stat['full_bonus'] += int(k > 0 and bonus); stat['k0'] += int(k == 0)
        new = xs[:n] + [y]
        if eos is not None and eos in new:
            out.extend(new[:new.index(eos) + 1]); break
        out.extend(new); last = y
    return out


def exact_joint(P, length, eos=None):
    """Exact distribution over sequences (truncated after the first eos if eos is given)."""
    res = {}
    def rec(seq, prob, last):
        if len(seq) == length or (eos is not None and seq and seq[-1] == eos):
            res[tuple(seq)] = res.get(tuple(seq), 0.0) + prob; return
        for a in range(P.shape[1]): rec(seq + [a], prob * P[last][a], a)
    rec([], 1.0, START); return res


def chi2_gate(P, Q, gamma, n_trials, seed, residual=True, length=3, eos=None):
    rng = np.random.default_rng(seed); ex = exact_joint(P, length, eos); keys = sorted(ex)
    idx = {k: i for i, k in enumerate(keys)}; cnt = np.zeros(len(keys)); stat = dict(rounds=0, zero_acc=0, full_bonus=0, k0=0)
    for _ in range(n_trials): cnt[idx[tuple(toy_spec_generate(P, Q, length, gamma, rng, residual, eos, stat))]] += 1
    exp = np.array([ex[k] for k in keys]) * n_trials
    assert exp.min() >= 10, f'expected count too small: {exp.min()}'
    chi2 = float(((cnt - exp) ** 2 / exp).sum()); dof = len(keys) - 1; p = float(sps.chi2.sf(chi2, dof))
    return dict(gamma=gamma, residual=residual, n=n_trials, chi2=chi2, dof=dof, p_value=p, min_expected=float(exp.min()),
                keys=[''.join(map(str, k)) for k in keys], target_prob=[ex[k] for k in keys], empirical_prob=(cnt / n_trials).tolist(), counts=cnt.tolist(), stat=stat)


def run_gate1a(n_trials=100_000, seed=20260101):
    """Exact sampler must NOT be rejected (p>=0.01) at gamma=2,3; the broken (p instead of residual) sampler MUST be (p<0.01)."""
    P, Q = make_markov_toy(); out = {}
    for g in (2, 3):
        r = chi2_gate(P, Q, g, n_trials, seed + g, True); out[f'exact_g{g}'] = r
        assert r['p_value'] >= 0.01, f'exact sampler rejected at gamma={g}: p={r["p_value"]}'
        assert r['stat']['zero_acc'] > 0 and r['stat']['full_bonus'] > 0, 'toy never exercised 0-accept / full-accept+bonus rounds'
        b = chi2_gate(P, Q, g, n_trials, seed + g, False); out[f'broken_g{g}'] = b
        assert b['p_value'] < 0.01, f'negative control NOT rejected at gamma={g}: p={b["p_value"]}'
    # EOS-termination variant (symbol 2 = EOS): speculative sampler vs exact truncated law
    e = chi2_gate(P, Q, 3, 20_000, seed + 99, True, 3, eos=2); out['exact_g3_eos'] = e
    assert e['p_value'] >= 0.01, f'EOS-truncation variant rejected: p={e["p_value"]}'
    return out


# ===================================================================== torch accept / reject core
def accept_reject_torch(xs, q, p, gen, residual=True):
    """xs [k] long; q [k,V] draft probs; p [k+1,V] target probs. One host sync for the accept mask, one for the sampled token.
    Returns (n_accepted, token tensor (0-dim), bonus_flag)."""
    k = xs.shape[0]
    if k > 0:
        idx = torch.arange(k, device=xs.device)
        ratio = p[idx, xs] / q[idx, xs].clamp_min(1e-30)
        u = torch.rand(k, device=xs.device, generator=gen)
        for j, rej in enumerate((u >= ratio).tolist()):          # accept iff u < min(1, p/q)
            if not rej: continue
            if residual:
                res = (p[j] - q[j]).clamp_min(0); s = res.sum()
                dist = torch.where(s > 1e-12, res / s.clamp_min(1e-30), p[j])   # fall back to p only if residual mass vanishes
            else:
                dist = p[j]
            return j, torch.multinomial(dist, 1, generator=gen)[0], False
    return k, torch.multinomial(p[k], 1, generator=gen)[0], True


class SpecDecoder:
    """Exact speculative sampler, batch size 1, temperature T (top-p = 1)."""

    def __init__(self, target, draft, eos_ids, temperature=1.0):
        self.target, self.draft, self.eos, self.T = target, draft, set(eos_ids), temperature
        self.dev = next(target.parameters()).device

    def _probs(self, logits): return F.softmax(logits.float() / self.T, dim=-1)

    def _tick(self):
        torch.cuda.synchronize(); return time.perf_counter()

    @_no_grad()
    def generate(self, prompt_ids, max_new, gamma, gen, ignore_eos=False, timed=False, check_cache=False, residual=True):
        from transformers import DynamicCache
        L = prompt_ids.shape[1]; tc, dc = DynamicCache(), DynamicCache(); tick = self._tick
        t_start = tick()
        if L > 1:
            self.target(input_ids=prompt_ids[:, :-1], past_key_values=tc, use_cache=True, logits_to_keep=1)
            self.draft(input_ids=prompt_ids[:, :-1], past_key_values=dc, use_cache=True, logits_to_keep=1)
        t_prefill = tick() - t_start
        last = prompt_ids[:, -1:]; clen = L - 1; out, rounds = [], []; draft_passes = 0; eos_hit = False
        while len(out) < max_new:
            k = min(gamma, max_new - len(out) - 1); c0 = clen
            if timed: t0 = tick()
            cur, xs, qs = last, [], []
            for _ in range(k):                                           # (1) draft proposal passes
                q = self._probs(self.draft(input_ids=cur, past_key_values=dc, use_cache=True).logits[:, -1])
                x = torch.multinomial(q, 1, generator=gen); qs.append(q[0]); xs.append(x[0, 0]); cur = x
            draft_passes += k
            if timed: t1 = tick()
            xs_t = torch.stack(xs) if k else torch.empty(0, dtype=torch.long, device=self.dev)   # (2) single target verification
            inp = torch.cat([last, xs_t.view(1, -1)], 1)
            p = self._probs(self.target(input_ids=inp, past_key_values=tc, use_cache=True).logits[0])
            if timed: t2 = tick()
            n, y, bonus = accept_reject_torch(xs_t, torch.stack(qs) if k else None, p, gen, residual)   # (3) accept / residual / bonus
            new = xs_t[:n].tolist() + [int(y)]
            if timed: t3 = tick()
            hit = (not ignore_eos) and any(t in self.eos for t in new)
            if hit:
                e = next(i for i, t in enumerate(new) if t in self.eos); new = new[:e + 1]; eos_hit = True
            out.extend(new); done = hit or len(out) >= max_new
            if not done:                                                  # (4) cache rollback / advancement
                tc.crop(c0 + 1 + n)
                if n < k: dc.crop(c0 + 1 + n)
                else:
                    self.draft(input_ids=(xs_t[-1].view(1, 1) if k else last), past_key_values=dc, use_cache=True, logits_to_keep=1); draft_passes += 1
                clen = c0 + 1 + n; last = torch.tensor([[new[-1]]], device=self.dev)
                if check_cache: assert tc.get_seq_length() == clen and dc.get_seq_length() == clen, (tc.get_seq_length(), dc.get_seq_length(), clen)
            if timed: t4 = tick()
            rounds.append(dict(k=k, n=n, examined=(n + 1 if n < k else k), emitted=len(new), bonus=bool(bonus and k > 0),
                               t_draft=(t1 - t0) if timed else 0., t_verify=(t2 - t1) if timed else 0.,
                               t_accept=(t3 - t2) if timed else 0., t_rollback=(t4 - t3) if timed else 0.))
            if done: break
        t_total = tick() - t_start
        return dict(tokens=out, rounds=rounds, t_prefill=t_prefill, t_total=t_total, eos_hit=eos_hit, draft_passes=draft_passes,
                    target_passes=len(rounds), prompt_len=L)


@_no_grad()
def target_only_generate(model, prompt_ids, max_new, gen, eos_ids, temperature=1.0, ignore_eos=False):
    """Matched baseline: one target step per token, identical cache style and RNG type."""
    from transformers import DynamicCache
    L = prompt_ids.shape[1]; cache = DynamicCache(); eos = set(eos_ids)
    t0 = sync_t()
    if L > 1: model(input_ids=prompt_ids[:, :-1], past_key_values=cache, use_cache=True, logits_to_keep=1)
    t_prefill = sync_t() - t0; cur, out, eos_hit = prompt_ids[:, -1:], [], False
    while len(out) < max_new:
        p = F.softmax(model(input_ids=cur, past_key_values=cache, use_cache=True).logits[:, -1].float() / temperature, -1)
        cur = torch.multinomial(p, 1, generator=gen); t = int(cur[0, 0]); out.append(t)
        if not ignore_eos and t in eos: eos_hit = True; break
    return dict(tokens=out, t_prefill=t_prefill, t_total=sync_t() - t0, eos_hit=eos_hit, target_passes=len(out), prompt_len=L)


def sync_t():
    torch.cuda.synchronize(); return time.perf_counter()


# ===================================================================== Gate 1B (real models)
@_no_grad()
def split_prefill_check(model, vocab, device, atol=0.25, rtol=1e-2, seed=0):
    """FP16 logits of magnitude ~10-30 have ulp 0.008-0.016, so a few-ulp (~0.06) discrepancy between kernel shapes is normal noise; a real cache/position bug gives O(1) errors,
    hence the default atol=0.25 (the observed value is always reported). Full forward vs prefill(20) -> verify(12 tokens) -> crop(26) -> forward(rest): logits must agree within FP16 tolerance."""
    from transformers import DynamicCache
    g = torch.Generator(device='cpu').manual_seed(seed); ids = torch.randint(0, vocab, (1, 48), generator=g).to(device)
    full = model(input_ids=ids).logits.float(); c = DynamicCache()
    a = model(input_ids=ids[:, :20], past_key_values=c, use_cache=True).logits.float()
    b = model(input_ids=ids[:, 20:32], past_key_values=c, use_cache=True).logits.float()
    c.crop(26); assert c.get_seq_length() == 26
    d = model(input_ids=ids[:, 26:], past_key_values=c, use_cache=True).logits.float()
    diff = max((a - full[:, :20]).abs().max().item(), (b - full[:, 20:32]).abs().max().item(), (d - full[:, 26:]).abs().max().item())
    ok = all(torch.allclose(x, y, atol=atol, rtol=rtol) for x, y in [(a, full[:, :20]), (b, full[:, 20:32]), (d, full[:, 26:])])
    pd_ = max((x.softmax(-1) - y.softmax(-1)).abs().max().item() for x, y in [(a, full[:, :20]), (b, full[:, 20:32]), (d, full[:, 26:])])
    return dict(max_abs_logit_diff=diff, max_abs_prob_diff=pd_, within_tol=bool(ok), atol=atol, rtol=rtol, strict_lt_1e2=bool(diff < 1e-2))


@_no_grad()
def run_gate1b(target, draft, tok, eos_ids, build_ids, device='cuda'):
    """Edge cases: variable gamma, max_new truncation, EOS termination, 0-accept & full+bonus rounds, cache-length invariant, split-prefill."""
    vocab = target.config.vocab_size; res = dict(split_prefill_target=split_prefill_check(target, vocab, device), split_prefill_draft=split_prefill_check(draft, vocab, device))
    for k, v in res.items(): assert v['within_tol'], f'{k} failed: {v}'
    dec = SpecDecoder(target, draft, eos_ids); gen = torch.Generator(device=device).manual_seed(1)
    ids = torch.tensor([build_ids('Name three primary colors.')], device=device); nrounds = dict(zero_acc=0, full_bonus=0); lens_ok = []
    for gamma in (1, 2, 4, 7):
        for max_new in (1, 2, 3, 7, 20):
            r = dec.generate(ids, max_new, gamma, gen, check_cache=True); t = r['tokens']
            assert 1 <= len(t) <= max_new, (gamma, max_new, len(t))
            assert (len(t) == max_new) or (t[-1] in eos_ids), 'stopped early without EOS'
            assert not any(x in eos_ids for x in t[:-1]), 'tokens after EOS'
            for rd in r['rounds']:
                nrounds['zero_acc'] += int(rd['k'] > 0 and rd['n'] == 0); nrounds['full_bonus'] += int(rd['bonus'])
            lens_ok.append((gamma, max_new, len(t)))
    assert nrounds['zero_acc'] > 0 and nrounds['full_bonus'] > 0, f'edge rounds not exercised: {nrounds}'
    # self-speculation (draft == target): acceptance must be ~100% (only fp16 shape-dependent noise)
    selfdec = SpecDecoder(target, target, eos_ids); r = selfdec.generate(ids, 24, 4, gen, ignore_eos=True, check_cache=True)
    acc = sum(x['n'] for x in r['rounds']) / max(1, sum(x['examined'] for x in r['rounds'])); assert acc > 0.9, f'self-speculation acceptance {acc}'
    # EOS: generate long on a short-answer prompt, the output must end exactly at the first EOS
    ids2 = torch.tensor([build_ids('Reply with exactly one word: yes')], device=device); r = dec.generate(ids2, 48, 4, gen, check_cache=True)
    assert r['tokens'][-1] in eos_ids or len(r['tokens']) == 48
    res.update(edge_rounds=nrounds, self_spec_acceptance=acc, n_edge_cases=len(lens_ok), eos_case_len=len(r['tokens']), passed=True)
    return res
