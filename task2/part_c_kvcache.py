"""Part C: KV-cache compression on Qwen2.5-1.5B-Instruct (FP16, SDPA, greedy) under one case-specific matched byte budget.
Policies: fp16 reference | sink+recent (FP16 eviction) | question-aware (SnapKV-inspired, FP16 eviction) | token-wise INT4 | channel-K/token-V (KIVI-style) INT4 | hybrid (FP16 + INT2).
Design choices
* Eviction/selection is SHARED across heads and layers (one int32 index array per prompt, 4 B per kept token, counted in the budget).
* Quantised policies are evaluated by encoding to a REAL bit-packed representation (uint8 payload, FP16 scale, FP16 offset=group min, FP16 residual tokens), counting its
  real tensor bytes, then decoding to FP16 before ordinary SDPA ("fake-execution": packed storage != GPU allocation, reported separately).
* Asymmetric uniform quantiser: x_hat = code*scale + offset, offset = group min (FP16), scale = (max-offset)/(2^b-1) (FP16), round-half-to-even, codes clipped to [0,2^b-1].
* Hybrid and eviction positions are never given gold evidence coordinates; importance uses only the question suffix."""
from __future__ import annotations
import gc, gzip, json, math, re, time
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from config import (KV_FILE, QUESTION_MARKER, QWEN_INSTRUCT, GROUP, SINK, RECENT, POLICIES, REF_SEED, KVGeom, m16, mb, Paths, ModeCfg, save_json, load_json, update_env)

NEG_INF = float("-inf")
LAYOUTS = {"tokenwise": ("tok", "tok"), "kivi": ("chan", "tok")}
ANSWER_RE = re.compile(r"(?<!\d)\d{5}(?!\d)")


def tsync():
    torch.cuda.synchronize()
    return time.perf_counter()


def tbytes(t):
    return t.numel() * t.element_size()


# =============================================================================== quantisation / packing
def _group_view(x, mode):
    B, H, T, d = x.shape
    if mode == "chan":   # keys: groups of 64 TOKENS per channel
        return x.reshape(B, H, T // GROUP, GROUP, d).permute(0, 1, 2, 4, 3)
    return x.reshape(B, H, T, d // GROUP, GROUP)  # token-wise: groups of 64 feature elements per token


def _ungroup(y, mode, shape):
    B, H, T, d = shape
    if mode == "chan":
        return y.permute(0, 1, 2, 4, 3).reshape(B, H, T, d)
    return y.reshape(B, H, T, d)


def quantize_groups(x, bits):
    xf = x.float()
    mn = xf.amin(-1).half()
    qmax = (1 << bits) - 1
    scale = ((xf.amax(-1) - mn.float()) / qmax).clamp_min(6.2e-5).half()
    codes = torch.round((xf - mn.float().unsqueeze(-1)) / scale.float().unsqueeze(-1)).clamp_(0, qmax).to(torch.uint8)
    return codes, scale, mn


def dequantize_groups(codes, scale, mn):
    return (codes.float() * scale.float().unsqueeze(-1) + mn.float().unsqueeze(-1)).half()


def pack_bits(codes, bits):
    per = 8 // bits
    c = codes.reshape(-1)
    pad = (-c.numel()) % per
    if pad:
        c = torch.cat([c, c.new_zeros(pad)])
    c = c.view(-1, per)
    out = torch.zeros(c.shape[0], dtype=torch.uint8, device=c.device)
    for i in range(per):
        out |= (c[:, i] << (bits * i)).to(torch.uint8)
    return out


def unpack_bits(packed, bits, numel):
    per, mask = 8 // bits, (1 << bits) - 1
    return torch.stack([(packed >> (bits * i)) & mask for i in range(per)], dim=1).reshape(-1)[:numel]


def pack_block(x, mode, bits):
    codes, scale, mn = quantize_groups(_group_view(x, mode), bits)
    return dict(packed=pack_bits(codes, bits), scale=scale, mn=mn, shape=tuple(x.shape), mode=mode, bits=bits, gshape=tuple(codes.shape))


def unpack_block(pk):
    codes = unpack_bits(pk["packed"], pk["bits"], math.prod(pk["gshape"])).reshape(pk["gshape"])
    return _ungroup(dequantize_groups(codes, pk["scale"], pk["mn"]), pk["mode"], pk["shape"])


def block_bytes(pk):
    return tbytes(pk["packed"]) + tbytes(pk["scale"]) + tbytes(pk["mn"])


def pack_layer(k, v, layout, bits):
    lk, lv = LAYOUTS[layout]
    n_full = (k.shape[2] // GROUP) * GROUP
    out = dict(k=None, v=None, k_res=k[:, :, n_full:].contiguous(), v_res=v[:, :, n_full:].contiguous())
    if n_full > 0:
        out["k"], out["v"] = pack_block(k[:, :, :n_full], lk, bits), pack_block(v[:, :, :n_full], lv, bits)
    return out


def unpack_layer(pl):
    if pl["k"] is None:
        return pl["k_res"], pl["v_res"]
    return torch.cat([unpack_block(pl["k"]), pl["k_res"]], 2), torch.cat([unpack_block(pl["v"]), pl["v_res"]], 2)


def layer_bytes(pl):
    return (block_bytes(pl["k"]) + block_bytes(pl["v"]) if pl["k"] is not None else 0) + tbytes(pl["k_res"]) + tbytes(pl["v_res"])


# =============================================================================== cache helpers
def _cache_cls():
    from transformers import DynamicCache
    return DynamicCache


def _kv(cache, i):
    if hasattr(cache, "layers"):
        l = cache.layers[i]
        return l.keys, l.values
    return cache.key_cache[i], cache.value_cache[i]


def kv_list(cache, nl):
    return [_kv(cache, i) for i in range(nl)]


def make_cache(kv):
    c = _cache_cls()()
    for i, (k, v) in enumerate(kv):
        c.update(k, v, i)
    return c


def clone_cache(c, nl):
    return make_cache([(k.clone(), v.clone()) for k, v in kv_list(c, nl)])


def crop_cache(c, nl, L):
    try:
        c.crop(L)
        return c
    except Exception:
        return make_cache([(k[:, :, :L].contiguous(), v[:, :, :L].contiguous()) for k, v in kv_list(c, nl)])


@dataclass
class KVState:
    cache: object
    next_pos: int          # absolute (RoPE) position id of the next token
    nl: int
    quant: tuple = None    # (layout, bits) when new tokens must be group-quantised as they complete 64-token groups
    q_end: int = 0         # number of leading physical tokens already quantised (multiple of 64)


def clone_state(s):
    return KVState(clone_cache(s.cache, s.nl), s.next_pos, s.nl, s.quant, s.q_end)


@torch.no_grad()
def quantize_tail(state):
    total = state.cache.get_seq_length()
    lk, lv = LAYOUTS[state.quant[0]]
    bits = state.quant[1]
    while total - state.q_end >= GROUP:
        s, e = state.q_end, state.q_end + GROUP
        for li in range(state.nl):
            k, v = _kv(state.cache, li)
            k[:, :, s:e] = unpack_block(pack_block(k[:, :, s:e], lk, bits))
            v[:, :, s:e] = unpack_block(pack_block(v[:, :, s:e], lv, bits))
        state.q_end = e


@torch.no_grad()
def feed(model, state, ids, keep=1, naive_positions=False):
    """Run `ids` through the model on top of state.cache. Positions are ABSOLUTE (original RoPE ids), physical cache_position is derived from the cache length."""
    n = ids.shape[1]
    kw = {}
    if not naive_positions:
        kw["position_ids"] = torch.arange(state.next_pos, state.next_pos + n, device=ids.device).unsqueeze(0)
    out = model(input_ids=ids, past_key_values=state.cache, use_cache=True, logits_to_keep=keep, **kw)
    state.next_pos += n
    if state.quant is not None:
        quantize_tail(state)
    return out.logits[:, -keep:].float()


@torch.no_grad()
def prefill(model, ctx_ids):
    cache = _cache_cls()()
    model(input_ids=ctx_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return cache


# =============================================================================== data / prompts
def load_cases(paths: Paths):
    with gzip.open(paths.data_dir / KV_FILE, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def prepare_prompt(tok, case, device):
    ut = case["user_text"]
    text = tok.apply_chat_template([{"role": "user", "content": ut}], tokenize=False, add_generation_prompt=True)
    shift = text.index(ut)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    qchar = shift + ut.rindex(QUESTION_MARKER)
    ctx_len = sum(1 for a, b in offs if a < qchar)
    straddle = offs[ctx_len - 1][1] > qchar
    es, ee = shift + case["evidence_char_start"], shift + case["evidence_char_end"]
    ev = [i for i, (a, b) in enumerate(offs) if b > a and a < ee and b > es]
    ans = tok(case["code"], add_special_tokens=False)["input_ids"]
    return dict(id=case["id"], case=case, ids=torch.tensor([ids], device=device), ctx_len=ctx_len, total_len=len(ids), n_suffix=len(ids) - ctx_len, evidence_idx=ev,
                ans_ids=torch.tensor([ans], device=device), code=case["code"], split_straddle=straddle)


def extract_answer(text):
    m = ANSWER_RE.search(text)
    return m.group(0) if m else None


# =============================================================================== importance scores (SnapKV-inspired, simplified, shared over heads/layers)
def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


@torch.no_grad()
def question_scores(model, cache, L, suffix_ids, geom):
    """Attention mass that the question-suffix queries (rotary-positioned, from the working SDPA model via q_proj hooks) place on every context key.
    Computed in masked FP32 against the existing rotary-positioned cached keys, softmax over [context + suffix] keys with causal masking,
    averaged over suffix tokens, query heads and layers -> one score per context position. (Simplified SnapKV: no pooling, no per-head selection.)"""
    nl, n, dev = geom.n_layers, suffix_ids.shape[1], suffix_ids.device
    cfgm = model.config
    Hq, d = cfgm.num_attention_heads, geom.head_dim
    grp = Hq // geom.n_kv_heads
    caps, hooks = [None] * nl, []
    for li, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.q_proj.register_forward_hook(lambda m, i, o, li=li: caps.__setitem__(li, o.detach())))
    try:
        pos = torch.arange(L, L + n, device=dev).unsqueeze(0)
        model(input_ids=suffix_ids, past_key_values=cache, use_cache=True, position_ids=pos, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    cos, sin = model.model.rotary_emb(torch.zeros(1, n, cfgm.hidden_size, device=dev, dtype=torch.float16), pos)
    Ltot = L + n
    allowed = torch.arange(Ltot, device=dev).unsqueeze(0) <= torch.arange(L, L + n, device=dev).unsqueeze(1)
    score = torch.zeros(L, device=dev, dtype=torch.float32)
    for li in range(nl):
        q = caps[li].view(1, n, Hq, d).transpose(1, 2)
        q = (q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)).float()
        k = _kv(cache, li)[0].repeat_interleave(grp, dim=1).float()
        s = (torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d)).masked_fill(~allowed, NEG_INF)
        score += torch.softmax(s, dim=-1)[..., :L].mean(dim=(0, 1, 2))
    return score / nl


# =============================================================================== budgets / plans
def evict_plan(geom, L, budget):
    n_keep = min(L, budget // (geom.fp16_token_bytes + 4))
    assert n_keep >= SINK + RECENT, f"budget too small for safeguards (n_keep={n_keep})"
    return n_keep, n_keep - SINK - RECENT


def hybrid_plan(geom, L, budget):
    n_fixed = SINK + RECENT
    for K_high in range(L - n_fixed, -1, -1):
        n_hi = n_fixed + K_high
        total = geom.fp16_token_bytes * n_hi + 4 * n_hi + mb(geom, L - n_hi, 2)
        if total <= budget:
            return K_high, total
    raise AssertionError("hybrid does not fit in the budget")


def rle(idx):
    idx = sorted(int(i) for i in idx)
    out = []
    for i in idx:
        if out and out[-1][1] == i:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return out


# =============================================================================== policy construction
@torch.no_grad()
def build_policy(policy, ctx_kv, L, scores, geom, budget):
    dev = ctx_kv[0][0].device
    ft = geom.fp16_token_bytes
    res = dict(keep=None, quant=None, q_end=0, enc_ms=0.0, dec_ms=0.0, info={})
    t0 = tsync()
    if policy == "fp16":
        keep = torch.arange(L, device=dev)
        res["kv"] = [(k.index_select(2, keep), v.index_select(2, keep)) for k, v in ctx_kv]  # editing path with 100% retention
        res["bytes"] = sum(tbytes(k) + tbytes(v) for k, v in res["kv"])
        assert res["bytes"] == m16(geom, L)
    elif policy in ("sink_recent", "question_aware"):
        n_keep, k_extra = evict_plan(geom, L, budget)
        sink, recent = torch.arange(0, SINK, device=dev), torch.arange(L - RECENT, L, device=dev)
        if policy == "sink_recent":
            extra = torch.arange(L - RECENT - k_extra, L - RECENT, device=dev)
        else:
            s = scores.clone(); s[sink] = NEG_INF; s[recent] = NEG_INF
            extra = s.topk(k_extra).indices if k_extra > 0 else torch.zeros(0, dtype=torch.long, device=dev)
        keep = torch.cat([sink, extra, recent]).sort().values
        assert keep.numel() == n_keep and torch.unique(keep).numel() == n_keep
        res["kv"] = [(k.index_select(2, keep), v.index_select(2, keep)) for k, v in ctx_kv]
        res["bytes"] = sum(tbytes(k) + tbytes(v) for k, v in res["kv"]) + tbytes(keep.to(torch.int32))
        assert res["bytes"] <= budget and budget - res["bytes"] < ft + 4, "must retain the largest legal number of FP16 positions"
        res["keep"], res["info"] = keep, dict(n_fp16_positions=n_keep, K_extra=k_extra)
    elif policy in ("tokenwise_int4", "kivi_int4"):
        layout = "tokenwise" if policy == "tokenwise_int4" else "kivi"
        packs = [pack_layer(k, v, layout, 4) for k, v in ctx_kv]
        t1 = tsync(); res["enc_ms"] = (t1 - t0) * 1e3
        res["bytes"] = sum(layer_bytes(p) for p in packs)
        assert res["bytes"] == budget, f"{policy}: packed bytes {res['bytes']} != M_4 {budget}"
        t2 = tsync()
        res["kv"] = [unpack_layer(p) for p in packs]
        res["dec_ms"] = (tsync() - t2) * 1e3
        res["quant"], res["q_end"] = (layout, 4), (L // GROUP) * GROUP
        res["info"] = dict(n_fp16_positions=L % GROUP)
        t0 = None
    elif policy == "hybrid":
        K_high, total = hybrid_plan(geom, L, budget)
        n_hi = SINK + RECENT + K_high
        sink, recent = torch.arange(0, SINK, device=dev), torch.arange(L - RECENT, L, device=dev)
        s = scores.clone(); s[sink] = NEG_INF; s[recent] = NEG_INF
        extra = s.topk(K_high).indices if K_high > 0 else torch.zeros(0, dtype=torch.long, device=dev)
        hi = torch.cat([sink, extra, recent]).sort().values
        m = torch.ones(L, dtype=torch.bool, device=dev); m[hi] = False
        low = m.nonzero().squeeze(1)                     # ascending original order
        n_lowq = (low.numel() // GROUP) * GROUP
        lowq, lowr = low[:n_lowq], low[n_lowq:]
        packs = []
        for k, v in ctx_kv:
            pl = dict(k=None, v=None)
            if n_lowq > 0:
                pl["k"] = pack_block(k.index_select(2, lowq), "chan", 2)
                pl["v"] = pack_block(v.index_select(2, lowq), "tok", 2)
            pl["k_hi"], pl["v_hi"] = k.index_select(2, hi), v.index_select(2, hi)
            pl["k_lr"], pl["v_lr"] = k.index_select(2, lowr), v.index_select(2, lowr)
            packs.append(pl)
        hi32 = hi.to(torch.int32)
        t1 = tsync(); res["enc_ms"] = (t1 - t0) * 1e3
        res["bytes"] = sum((block_bytes(p["k"]) + block_bytes(p["v"]) if p["k"] is not None else 0) + tbytes(p["k_hi"]) + tbytes(p["v_hi"]) + tbytes(p["k_lr"]) + tbytes(p["v_lr"]) for p in packs) + tbytes(hi32)
        assert res["bytes"] == total and res["bytes"] <= budget, f"hybrid bytes {res['bytes']} vs plan {total} vs budget {budget}"
        t2 = tsync()
        kv = []
        for (k0, v0), p in zip(ctx_kv, packs):
            kw, vw = torch.empty_like(k0), torch.empty_like(v0)
            if n_lowq > 0:
                kw.index_copy_(2, lowq, unpack_block(p["k"])); vw.index_copy_(2, lowq, unpack_block(p["v"]))
            kw.index_copy_(2, hi, p["k_hi"]); vw.index_copy_(2, hi, p["v_hi"])
            kw.index_copy_(2, lowr, p["k_lr"]); vw.index_copy_(2, lowr, p["v_lr"])
            kv.append((kw, vw))
        res["kv"] = kv
        res["dec_ms"] = (tsync() - t2) * 1e3
        res["keep"] = hi
        res["info"] = dict(n_fp16_positions=n_hi, K_high=K_high, n_int2_positions=n_lowq, n_low_fp16_residual=int(lowr.numel()), index_bytes=tbytes(hi32))
        t0 = None
    else:
        raise ValueError(policy)
    if t0 is not None:
        res["enc_ms"] = (tsync() - t0) * 1e3
    return res


def recon_stats(ctx_kv, kv):
    vals = []
    for (k0, v0), (k1, v1) in zip(ctx_kv, kv):
        vals.append(torch.stack([((k0.float() - k1.float()) ** 2).mean(), ((v0.float() - v1.float()) ** 2).mean(),
                                 F.cosine_similarity(k0.float(), k1.float(), dim=-1).mean(), F.cosine_similarity(v0.float(), v1.float(), dim=-1).mean()]))
    a = torch.stack(vals).cpu().numpy()
    return dict(k_mse=float(a[:, 0].mean()), v_mse=float(a[:, 1].mean()), k_cos=float(a[:, 2].mean()), v_cos=float(a[:, 3].mean()), per_layer=a.tolist())


@torch.no_grad()
def greedy_generate(model, state, first_logits, eos_ids, max_new):
    dev = first_logits.device
    gen, nxt, feeds = [], int(first_logits[0].argmax()), 0
    t0 = tsync()
    for _ in range(max_new):
        gen.append(nxt)
        if nxt in eos_ids:
            break
        lg = feed(model, state, torch.tensor([[nxt]], device=dev), keep=1)[0]
        feeds += 1
        nxt = int(lg[0].argmax())
    return gen, feeds, (tsync() - t0) * 1e3


@torch.no_grad()
def run_policy(model, tok, policy, P, ctx_cache, scores, ref, geom, budget, eos_ids, max_new, score_ms):
    L, nl = P["ctx_len"], geom.n_layers
    suffix, ans = P["ids"][:, L:], P["ans_ids"]
    torch.cuda.synchronize(); gc.collect(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    ctx_kv = kv_list(ctx_cache, nl)
    built = build_policy(policy, ctx_kv, L, scores, geom, budget)
    state = KVState(make_cache(built["kv"]), L, nl, built["quant"], built["q_end"])
    recon = recon_stats(ctx_kv, built["kv"]) if policy in ("tokenwise_int4", "kivi_int4", "hybrid") else None
    built["kv"] = None
    t0 = tsync()
    post = feed(model, state, suffix, keep=1)[0]                       # [1,V]  post-prefill logits (after the question)
    suffix_ms = (tsync() - t0) * 1e3
    n_ans = ans.shape[1]
    st2 = clone_state(state)
    logits_all = post if n_ans == 1 else torch.cat([post, feed(model, st2, ans[:, :-1], keep=n_ans - 1)[0]], 0)   # teacher-forced answer positions
    del st2
    assert bool(torch.isfinite(logits_all).all()), f"non-finite logits ({policy})"
    logp = torch.log_softmax(logits_all, -1)
    nll = -logp[torch.arange(n_ans, device=logp.device), ans[0]]
    out = dict(nll=float(nll.mean()), nll_sum=float(nll.sum()))
    if policy == "fp16":
        ref["logp"] = logp
        out.update(kl_post=0.0, kl_tf=0.0)
    else:
        kl = (ref["logp"].exp() * (ref["logp"] - logp)).sum(-1)
        out.update(kl_post=float(kl[0]), kl_tf=float(kl.mean()))
    gen, feeds, gen_ms = greedy_generate(model, state, post, eos_ids, max_new)
    text = tok.decode([g for g in gen if g not in eos_ids], skip_special_tokens=True)
    ext = extract_answer(text)
    peak = torch.cuda.max_memory_allocated() / 2**20
    ft = geom.fp16_token_bytes
    n_extra = P["n_suffix"] + feeds
    if policy == "fp16": live = m16(geom, L + n_extra)
    elif policy in ("tokenwise_int4", "kivi_int4"): live = mb(geom, L + n_extra, 4)
    else: live = built["bytes"] + ft * n_extra
    ev = set(P["evidence_idx"])
    keep_list = built["keep"].tolist() if built["keep"] is not None else None
    if policy == "fp16": ev_ret = 1.0
    elif keep_list is not None: ev_ret = len(ev & set(keep_list)) / max(1, len(ev))
    else: ev_ret = None
    out.update(text=text, extracted=ext, correct=bool(ext == P["code"]), bytes=int(built["bytes"]), budget_bytes=int(budget), frac_fp16=built["bytes"] / m16(geom, L),
               evidence_retained=ev_ret, kept_intervals=(rle(keep_list) if keep_list is not None and policy != "fp16" else None), n_gen_tokens=len(gen), n_decode_feeds=feeds,
               score_ms=score_ms if policy in ("question_aware", "hybrid") else 0.0, compress_ms=built["enc_ms"], decompress_ms=built["dec_ms"], suffix_ms=suffix_ms, decode_ms=gen_ms,
               peak_alloc_MB=peak, peak_delta_MB=peak - base / 2**20, live_total_bytes=int(live), shared_decode_bytes=int(ft * n_extra), info=built["info"], recon=recon)
    return out


# =============================================================================== C1 validation
@torch.no_grad()
def c1_validate(model, tok, prompts, geom, eos_ids, max_new, paths):
    nl, rows = geom.n_layers, []
    for P in prompts:
        L = P["ctx_len"]
        full = model(input_ids=P["ids"], use_cache=False, logits_to_keep=1).logits[0, -1].float()
        ctx = prefill(model, P["ids"][:, :L])
        ctx_kv = kv_list(ctx, nl)
        stA = KVState(clone_cache(ctx, nl), L, nl)                                   # plain split prefill/decode
        lA = feed(model, stA, P["ids"][:, L:])[0, 0]
        built = build_policy("fp16", ctx_kv, L, None, geom, mb(geom, L, 4))           # 100% retention through the cache-editing path
        stB = KVState(make_cache(built["kv"]), L, nl)
        lB = feed(model, stB, P["ids"][:, L:])[0, 0]
        genB, _, _ = greedy_generate(model, stB, lB.unsqueeze(0), eos_ids, max_new)
        hf = model.generate(input_ids=P["ids"], attention_mask=torch.ones_like(P["ids"]), do_sample=False, max_new_tokens=max_new, repetition_penalty=1.0,
                            temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)[0, P["ids"].shape[1]:].tolist()
        lpF, lpA, lpB = (torch.log_softmax(x, -1) for x in (full, lA, lB))
        kl = lambda a, b: float((a.exp() * (a - b)).sum())
        # RoPE / physical-length consistency with eviction: absolute ids vs naive (physical) ids
        sr = build_policy("sink_recent", ctx_kv, L, None, geom, mb(geom, L, 4))
        n_keep = sr["info"]["n_fp16_positions"]
        stE = KVState(make_cache(sr["kv"]), L, nl)
        lE = feed(model, stE, P["ids"][:, L:])[0, 0]
        assert stE.cache.get_seq_length() == n_keep + P["n_suffix"] and stE.next_pos == P["total_len"]
        stN = KVState(make_cache(sr["kv"]), L, nl)
        lN = feed(model, stN, P["ids"][:, L:], naive_positions=True)[0, 0]
        row = dict(id=P["id"], L_ctx=L, max_abs_full_vs_split=float((full - lA).abs().max()), max_abs_full_vs_edit100=float((full - lB).abs().max()),
                   allclose_atol1e2_rtol1e2=bool(torch.allclose(full, lB, atol=1e-2, rtol=1e-2)), atol1e2_pass=bool((full - lB).abs().max() <= 1e-2),
                   kl_full_vs_split=kl(lpF, lpA), kl_full_vs_edit100=kl(lpF, lpB), top1_equal=bool(int(full.argmax()) == int(lB.argmax()) == int(lA.argmax())),
                   all_finite=bool(torch.isfinite(full).all() and torch.isfinite(lA).all() and torch.isfinite(lB).all()), generation_matches_hf_generate=(genB == hf), my_generation=genB, hf_generation=hf,
                   rope_check_sink_recent=dict(n_keep=n_keep, physical_len_after_suffix=stE.cache.get_seq_length(), next_abs_pos=stE.next_pos, total_len=P["total_len"],
                                               kl_vs_full_abs_position_ids=kl(lpF, torch.log_softmax(lE, -1)), kl_vs_full_naive_physical_position_ids=kl(lpF, torch.log_softmax(lN, -1))))
        assert row["all_finite"], f"non-finite logits {P['id']}"
        assert row["kl_full_vs_edit100"] < 1e-3, f"100%-cache editing path deviates from full forward: {row}"
        rows.append(row)
    save_json(rows, paths.part_c / "c1_validation.json")
    return rows


# =============================================================================== stats
def paired_bootstrap(a, b, n_boot, seed=REF_SEED):
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(1)
    return dict(diff=float(d.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)), n=int(len(d)), n_boot=int(n_boot))


PAIRS = [("question_aware", "sink_recent"), ("kivi_int4", "tokenwise_int4"), ("hybrid", "question_aware"), ("hybrid", "kivi_int4"), ("hybrid", "tokenwise_int4"),
         ("hybrid", "sink_recent"), ("sink_recent", "fp16"), ("question_aware", "fp16"), ("tokenwise_int4", "fp16"), ("kivi_int4", "fp16"), ("hybrid", "fp16")]


def summarize_records(recs, n_boot):
    pol = {p: [r["policies"][p] for r in recs] for p in POLICIES}
    ref_ok = np.array([x["correct"] for x in pol["fp16"]])
    S = dict(n_prompts=len(recs), fp16_reference_accuracy=float(ref_ok.mean()), policies={}, comparisons=[], breakdown={})
    for p, xs in pol.items():
        c = np.array([x["correct"] for x in xs])
        ev = [x["evidence_retained"] for x in xs if x["evidence_retained"] is not None]
        S["policies"][p] = dict(acc=float(c.mean()), acc_cond_ref_correct=float(c[ref_ok].mean()) if ref_ok.any() else None, n_cond=int(ref_ok.sum()),
                                nll=float(np.mean([x["nll"] for x in xs])), kl_post=float(np.mean([x["kl_post"] for x in xs])), kl_tf=float(np.mean([x["kl_tf"] for x in xs])),
                                evidence_retained=float(np.mean(ev)) if (ev and p not in ("tokenwise_int4", "kivi_int4")) else None, bytes=float(np.mean([x["bytes"] for x in xs])),
                                frac_fp16=float(np.mean([x["frac_fp16"] for x in xs])), live_total_bytes=float(np.mean([x["live_total_bytes"] for x in xs])),
                                shared_decode_bytes=float(np.mean([x["shared_decode_bytes"] for x in xs])), n_fp16_positions=float(np.mean([x["info"].get("n_fp16_positions", 0) for x in xs])),
                                **{k: float(np.mean([x[k] for x in xs])) for k in ("score_ms", "compress_ms", "decompress_ms", "suffix_ms", "decode_ms", "peak_alloc_MB", "peak_delta_MB")},
                                prefill_ms=float(np.mean([r["prefill_ms"] for r in recs])),
                                k_mse=float(np.mean([x["recon"]["k_mse"] for x in xs])) if xs[0]["recon"] else None, v_mse=float(np.mean([x["recon"]["v_mse"] for x in xs])) if xs[0]["recon"] else None)
    for a, b in PAIRS:
        ca, cb = (np.array([x["correct"] for x in pol[q]], float) for q in (a, b))
        row = dict(a=a, b=b, acc=paired_bootstrap(ca, cb, n_boot))
        if ref_ok.any():
            row["acc_cond"] = paired_bootstrap(ca[ref_ok], cb[ref_ok], n_boot)
        row["nll"] = paired_bootstrap([x["nll"] for x in pol[a]], [x["nll"] for x in pol[b]], n_boot)
        S["comparisons"].append(row)
    for fac, key in (("context_tokens", "ctx_target"), ("evidence_position", "position"), ("distractors", "distractors")):
        S["breakdown"][fac] = {}
        for val in sorted({r[key] for r in recs}, key=str):
            idx = [i for i, r in enumerate(recs) if r[key] == val]
            S["breakdown"][fac][str(val)] = {p: dict(n=len(idx), acc=float(np.mean([pol[p][i]["correct"] for i in idx])),
                                                     evidence_retained=(float(np.mean([pol[p][i]["evidence_retained"] for i in idx])) if pol[p][0]["evidence_retained"] is not None and p not in ("tokenwise_int4", "kivi_int4") else None))
                                             for p in POLICIES}
    cells = {}
    for r in recs:
        cells.setdefault(f"ctx{r['ctx_target']}_{r['position']}_d{r['distractors']}", []).append(r["policies"]["fp16"]["correct"])
    S["c1_fp16_cell_accuracy"] = {k: dict(acc=float(np.mean(v)), n=len(v)) for k, v in sorted(cells.items())}
    S["length_audit"] = dict(ctx_len_mean=float(np.mean([r["L_ctx"] for r in recs])), total_len_min=int(min(r["L_total"] for r in recs)), total_len_max=int(max(r["L_total"] for r in recs)),
                             split_straddle=int(sum(r["split_straddle"] for r in recs)))
    return S


# =============================================================================== memory timeline (analytic serialized bytes)
def components(policy, geom, L, n_extra):
    ft, G = geom.fp16_token_bytes, GROUP
    budget = mb(geom, L, 4)
    if policy == "fp16":
        return dict(packed=0, ctx_fp16=ft * L, index=0, shared_fp16=ft * n_extra)
    if policy in ("sink_recent", "question_aware"):
        n_keep, _ = evict_plan(geom, L, budget)
        return dict(packed=0, ctx_fp16=ft * n_keep, index=4 * n_keep, shared_fp16=ft * n_extra)
    if policy in ("tokenwise_int4", "kivi_int4"):
        P = L + n_extra
        resid_tok = P % G
        shared_tok = min(resid_tok, n_extra)
        return dict(packed=2 * geom.chan * (P // G) * (G * 4 // 8 + 4), ctx_fp16=ft * (resid_tok - shared_tok), index=0, shared_fp16=ft * shared_tok)
    K_high, _ = hybrid_plan(geom, L, budget)
    n_hi = SINK + RECENT + K_high
    n_low = L - n_hi
    return dict(packed=2 * geom.chan * (n_low // G) * (G * 2 // 8 + 4), ctx_fp16=ft * (n_hi + n_low % G), index=4 * n_hi, shared_fp16=ft * n_extra)


def memory_timeline(geom, prompts):
    rows, seen = [], set()
    for P in prompts:
        if P["case"]["target_tokens"] in seen:
            continue
        seen.add(P["case"]["target_tokens"])
        L, ns = P["ctx_len"], P["n_suffix"]
        for label, n_extra in [("pre-question (context only)", 0), ("after question suffix", ns)] + [(f"after {t} generated tokens", ns + t) for t in (1, 3, 5)]:
            for p in POLICIES:
                c = components(p, geom, L, n_extra)
                rows.append(dict(ctx_target=P["case"]["target_tokens"], L_ctx=L, policy=p, step=label, n_extra=n_extra, total=sum(c.values()), **c))
    return rows


# =============================================================================== packed encode/decode microbenchmarks
def _timed_cuda(fn, reps, warmup=2):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = tsync(); fn(); ts.append((tsync() - t0) * 1e3)
    return float(np.mean(ts)), float(np.std(ts))


@torch.no_grad()
def bench_pack(model, geom, cfg: ModeCfg, device):
    nl, H, d = geom.n_layers, geom.n_kv_heads, geom.head_dim
    rows = []
    for B in cfg.c_bench_B:
        for L in cfg.c_bench_L:
            gen = torch.Generator(device=device).manual_seed(REF_SEED + L + B)
            kv = [(torch.randn(B, H, L, d, device=device, dtype=torch.float16, generator=gen), torch.randn(B, H, L, d, device=device, dtype=torch.float16, generator=gen)) for _ in range(nl)]
            ids = torch.randint(0, 1000, (B, 1), device=device)
            pos = torch.full((B, 1), L, device=device)
            fp16_bytes = sum(tbytes(k) + tbytes(v) for k, v in kv)
            cache = make_cache(kv)

            def step_fp16():
                model(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache.crop(L)
            fp16_ms = _timed_cuda(step_fp16, cfg.c_bench_reps)
            del cache; gc.collect(); torch.cuda.empty_cache()
            for name, (layout, bits) in (("tokenwise_int4", ("tokenwise", 4)), ("kivi_int4", ("kivi", 4)), ("kivi_int2", ("kivi", 2))):
                holder = {}
                def enc(): holder["p"] = [pack_layer(k, v, layout, bits) for k, v in kv]
                enc_ms = _timed_cuda(enc, cfg.c_bench_reps)
                packed = holder["p"]
                nbytes = sum(layer_bytes(p) for p in packed)
                dec_ms = _timed_cuda(lambda: [unpack_layer(p) for p in packed], cfg.c_bench_reps)

                def step_q():
                    c = make_cache([unpack_layer(p) for p in packed])
                    model(input_ids=ids, position_ids=pos, past_key_values=c, use_cache=True, logits_to_keep=1)
                q_ms = _timed_cuda(step_q, cfg.c_bench_reps)
                rows.append(dict(B=B, L=L, layout=name, reps=cfg.c_bench_reps, pack_ms_mean=enc_ms[0], pack_ms_std=enc_ms[1], unpack_ms_mean=dec_ms[0], unpack_ms_std=dec_ms[1],
                                 serialized_bytes=nbytes, formula_bytes=B * mb(geom, L, bits), fp16_bytes=fp16_bytes, fraction_of_fp16=nbytes / fp16_bytes,
                                 decode_step_fp16_ms_mean=fp16_ms[0], decode_step_fp16_ms_std=fp16_ms[1], decode_step_unpack_plus_sdpa_ms_mean=q_ms[0], decode_step_unpack_plus_sdpa_ms_std=q_ms[1]))
                assert nbytes == B * mb(geom, L, bits), f"serialized bytes {nbytes} != formula {B * mb(geom, L, bits)}"
                print(f"[C] bench B={B} L={L} {name}: pack {enc_ms[0]:.1f} ms unpack {dec_ms[0]:.1f} ms step(fp16) {fp16_ms[0]:.1f} step(q) {q_ms[0]:.1f}")
                del packed, holder; gc.collect(); torch.cuda.empty_cache()
            del kv; gc.collect(); torch.cuda.empty_cache()
    return rows


# =============================================================================== driver
def load_model(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN_INSTRUCT)
    try:
        model = AutoModelForCausalLM.from_pretrained(QWEN_INSTRUCT, dtype=torch.float16, attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(QWEN_INSTRUCT, torch_dtype=torch.float16, attn_implementation="sdpa")
    return tok, model.to(device).eval()


def run_part_c(cfg: ModeCfg, paths: Paths, device="cuda", force=False):
    tok, model = load_model(device)
    c = model.config
    geom = KVGeom(c.num_hidden_layers, c.num_key_value_heads, getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads)
    from part_a_attention import detect_sdpa_backend
    qd = torch.randn(1, c.num_attention_heads, 512, geom.head_dim, device=device, dtype=torch.float16)
    rev = getattr(c, "_commit_hash", None)
    try:
        import huggingface_hub
        rev = rev or huggingface_hub.HfApi().model_info(QWEN_INSTRUCT).sha
    except Exception:
        pass
    update_env(paths, model_revision=rev, tokenizer=type(tok).__name__, tokenizer_vocab_size=len(tok), attention_implementation=getattr(c, "_attn_implementation", "sdpa"),
               kv_geometry=dict(n_layers=geom.n_layers, n_kv_heads=geom.n_kv_heads, head_dim=geom.head_dim, chan=geom.chan), sdpa_dispatch_prefill_fp16_d128=detect_sdpa_backend(qd, qd[:, :1].expand_as(qd).contiguous(), qd))
    eos_ids = {x for x in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")) if x is not None}
    cases = load_cases(paths)
    if cfg.c_prompts is not None and cfg.c_prompts < len(cases):
        cases = [cases[i] for i in np.linspace(0, len(cases) - 1, cfg.c_prompts).astype(int)]
    prompts = [prepare_prompt(tok, cs, device) for cs in cases]
    print(f"[C] {len(prompts)} prompts; ctx_len range {min(p['ctx_len'] for p in prompts)}-{max(p['ctx_len'] for p in prompts)}")
    # ---- C1 equivalence gate (stratified subset)
    vi = np.linspace(0, len(prompts) - 1, min(cfg.c_validate_n, len(prompts))).astype(int)
    c1 = c1_validate(model, tok, [prompts[i] for i in vi], geom, eos_ids, cfg.c_max_new, paths)
    print(f"[C1] gate passed on {len(c1)} prompts; max |logit diff| = {max(r['max_abs_full_vs_edit100'] for r in c1):.4f}; generation == HF generate: {all(r['generation_matches_hf_generate'] for r in c1)}")
    # ---- main evaluation loop (resumable at prompt level)
    jl = paths.part_c / "per_prompt.jsonl"
    done = set()
    if jl.exists() and not force:
        done = {json.loads(l)["id"] for l in open(jl) if l.strip()}
    elif jl.exists():
        jl.unlink()
    with open(jl, "a") as fout:
        for n, P in enumerate(prompts):
            if P["id"] in done:
                continue
            L, nl = P["ctx_len"], geom.n_layers
            budget = mb(geom, L, 4)
            torch.cuda.synchronize(); t0 = tsync()
            ctx = prefill(model, P["ids"][:, :L])
            prefill_ms = (tsync() - t0) * 1e3
            t0 = tsync()
            scores = question_scores(model, ctx, L, P["ids"][:, L:], geom)
            score_ms = (tsync() - t0) * 1e3
            ctx = crop_cache(ctx, nl, L)
            assert ctx.get_seq_length() == L
            ref, pol = {}, {}
            for p in POLICIES:
                pol[p] = run_policy(model, tok, p, P, ctx, scores, ref, geom, budget, eos_ids, cfg.c_max_new, score_ms)
            rec = dict(id=P["id"], ctx_target=P["case"]["target_tokens"], position=P["case"]["position"], distractors=P["case"]["distractors"], code=P["code"],
                       L_ctx=L, L_total=P["total_len"], n_suffix=P["n_suffix"], n_evidence_tokens=len(P["evidence_idx"]), evidence_token_span=[min(P["evidence_idx"]), max(P["evidence_idx"]) + 1],
                       split_straddle=bool(P["split_straddle"]), budget_bytes=int(budget), fp16_bytes=int(m16(geom, L)), prefill_ms=prefill_ms, policies=pol)
            fout.write(json.dumps(rec) + "\n"); fout.flush()
            print(f"[C] {n + 1}/{len(prompts)} {P['id']} L={L} " + " ".join(f"{p[:6]}={'Y' if pol[p]['correct'] else 'n'}" for p in POLICIES))
            del ctx, scores; gc.collect(); torch.cuda.empty_cache()
    recs = [json.loads(l) for l in open(jl) if l.strip()]
    keep_ids = {p["id"] for p in prompts}
    recs = [r for r in recs if r["id"] in keep_ids]
    summary = summarize_records(recs, cfg.c_boot)
    # ---- appendix: per-layer reconstruction errors
    layer = {}
    for p in ("tokenwise_int4", "kivi_int4", "hybrid"):
        arr = np.mean([r["policies"][p]["recon"]["per_layer"] for r in recs], axis=0)  # [n_layers,4]
        layer[p] = dict(k_mse=arr[:, 0].tolist(), v_mse=arr[:, 1].tolist(), k_cos=arr[:, 2].tolist(), v_cos=arr[:, 3].tolist())
    summary["recon_per_layer"] = layer
    save_json(summary, paths.part_c / "summary.json")
    # ---- qualitative traces (fixed ids, fall back to first available)
    want = ["KV-2048-start-2-00", "KV-2048-middle-8-00", "KV-4096-middle-8-00", "KV-4096-end-2-00"]
    byid = {r["id"]: r for r in recs}
    chosen = [byid[i] for i in want if i in byid]
    chosen += [r for r in recs if r not in chosen][: max(0, 4 - len(chosen))]
    cases_by_id = {cs["id"]: cs for cs in cases}
    qual = []
    for r in chosen[:4]:
        cs = cases_by_id[r["id"]]
        entry = dict(id=r["id"], code=r["code"], L_ctx=r["L_ctx"], evidence_text=cs["evidence_text"], evidence_char_span=[cs["evidence_char_start"], cs["evidence_char_end"]],
                     evidence_token_span=r["evidence_token_span"], policies={})
        for p in POLICIES:
            x = r["policies"][p]
            mask = None
            if x["kept_intervals"] is not None:
                bits = ["0"] * r["L_ctx"]
                for a, b in x["kept_intervals"]:
                    for i in range(a, b): bits[i] = "1"
                mask = "".join(bits)
            entry["policies"][p] = dict(output=x["text"], extracted=x["extracted"], correct=x["correct"], fp16_retained_intervals=x["kept_intervals"], fp16_token_mask=mask,
                                        evidence_retained=x["evidence_retained"], bytes=x["bytes"])
        qual.append(entry)
    save_json(qual, paths.part_c / "qualitative_C_cases.json")
    save_json(memory_timeline(geom, prompts), paths.part_c / "memory_timeline.json")
    save_json(bench_pack(model, geom, cfg, device), paths.part_c / "bench_pack.json")
    return summary
