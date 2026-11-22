"""Part B: multi-query associative recall (MQAR) with small decoder-only Transformers trained from scratch.
Only the attention operator changes between variants (identical q/k/v/o projections, norms, MLP, optimiser, budget).
Variants: dense, sliding window W=64, local/dilated mix, causal ELU+1 linear attention, and B3 (gated local window + decaying recurrent state)."""
from __future__ import annotations
import gzip, json, math, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import (MQAR_T, MQAR_VOCAB, MQAR_D, MQAR_H, MQAR_FF, MQAR_LAYERS, DIST_BINS, TRAIN_CFG, B3_PRESETS, MQAR_TEST_FILE, MQAR_DEV_FILE,
                    MQAR_GENERATOR_DIR, REF_SEED, Paths, ModeCfg, save_json, load_json, set_seed)

DH = MQAR_D // MQAR_H  # 32
LINEAR_CHUNK = 64


# =============================================================================== data
def _gen(paths: Paths):
    d = str(paths.data_dir / MQAR_GENERATOR_DIR)
    if d not in sys.path:
        sys.path.insert(0, d)
    import mqar_generator
    return mqar_generator


def _to_tensors(recs):
    t = lambda key: torch.tensor([r[key] for r in recs], dtype=torch.long)
    return dict(tokens=t("tokens"), qpos=t("query_positions"), ans=t("answer_ids"), src=t("source_positions"), dist=t("distances"))


def load_split(path):
    cells = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                cells.setdefault((r["K"], r["regime"]), []).append(r)
    return {k: _to_tensors(v) for k, v in cells.items()}, cells


def build_pool(paths: Paths, K: int, regime: str, n: int):
    f = paths.cache / f"pool_{regime}_K{K}_n{n}.npz"
    if f.exists():
        z = np.load(f)
        return {k: torch.from_numpy(z[k]) for k in ("tokens", "qpos", "ans")}
    print(f"[B] generating training pool {regime} K={K} n={n} (cached afterwards)")
    gen = _gen(paths)
    recs = [gen.make_example("train", K, regime, i) for i in range(n)]
    arr = dict(tokens=np.array([r["tokens"] for r in recs], dtype=np.uint8), qpos=np.array([r["query_positions"] for r in recs], dtype=np.int16),
               ans=np.array([r["answer_ids"] for r in recs], dtype=np.int16))
    np.savez(f, **arr)
    return {k: torch.from_numpy(v) for k, v in arr.items()}


def _check_example(ex):
    K, x = ex["K"], ex["tokens"]
    qp, src, ans, dist = ex["query_positions"], ex["source_positions"], ex["answer_ids"], ex["distances"]
    assert len(qp) == len(src) == len(ans) == len(dist) == K, "per-query source/query/answer/distance fields must all be saved"
    structural = set(range(2 * K)) | set(qp)
    for j in range(K):
        assert 64 <= x[2 * j] < 128 and 128 <= x[2 * j + 1] < 192
    for p in range(len(x)):
        if p not in structural:
            assert 2 <= x[p] < 64, "answer values / keys must not appear in filler slots"
    for p, s, a, d in zip(qp, src, ans, dist):
        assert x[p] == x[s] and x[s + 1] == a and p - s == d


def _check_regime(regime, dists, label):
    d = np.asarray(dists)
    if regime == "near":
        assert d.max() < 64, f"{label}: near distances must be < 64"
    elif regime == "far":
        assert d.min() >= 128 and d.max() <= 250, f"{label}: far distances must lie in [128,250]"
        assert (d % 4 != 0).mean() > 0.2, f"{label}: far distances must include offsets not divisible by 4"
        assert len(np.unique(d)) > 20, f"{label}: far distances must not be a fixed offset"
    else:
        assert d.min() < 64 and d.max() >= 128, f"{label}: mixed must span near and far distances"


def verify_invariants(paths: Paths, n_train_check: int = 200):
    gen = _gen(paths)
    report = {"train_generator": {}, "frozen": {}}
    for regime in ("near", "far", "mixed"):
        for K in (4, 8, 16):
            ds = []
            for i in range(n_train_check):
                ex = gen.make_example("train", K, regime, i)
                gen.validate(ex); _check_example(ex); ds += ex["distances"]
            _check_regime(regime, ds, f"train {regime} K={K}")
            report["train_generator"][f"{regime}_K{K}"] = dict(n_queries=len(ds), min=int(min(ds)), max=int(max(ds)), frac_not_div4=float((np.array(ds) % 4 != 0).mean()), n_unique=len(set(ds)))
    for split, fname in (("development", MQAR_DEV_FILE), ("test", MQAR_TEST_FILE)):
        _, raw = load_split(paths.data_dir / fname)
        for (K, regime), recs in raw.items():
            ds = []
            for r in recs:
                gen.validate(r); _check_example(r); ds += r["distances"]
            _check_regime(regime, ds, f"{split} {regime} K={K}")
            report["frozen"][f"{split}_{regime}_K{K}"] = dict(n_sequences=len(recs), n_queries=len(ds), min=int(min(ds)), max=int(max(ds)))
    report["status"] = "all invariants passed"
    save_json(report, paths.part_b / "mqar_invariants.json")
    return report


# =============================================================================== attention operators
_MASKS = {}


def get_mask(kind, T, H, device, W=64):
    key = (kind, T, H, str(device), W)
    if key not in _MASKS:
        i = torch.arange(T, device=device).unsqueeze(1)
        j = torch.arange(T, device=device).unsqueeze(0)
        diff = i - j
        causal = diff >= 0
        local = causal & (diff < W)
        if kind == "window":
            m = local[None, None]
        else:  # dilated mix: heads 0,1 local W=64 ; heads 2,3 offsets {0,4,...,252}
            assert H == 4
            dil = causal & (diff <= 252) & (diff % 4 == 0)
            m = torch.stack([local, local, dil, dil]).unsqueeze(0)
        _MASKS[key] = m
    return _MASKS[key]


def window_attention_blocked(q, k, v, W):
    """Exact sliding window (offsets 0..W-1) via block-banded attention: every query block of size W attends to [previous block, own block]. O(T*W)."""
    B, H, T, D = q.shape
    assert T % W == 0
    n = T // W
    qb, kb, vb = q.reshape(B * H, n, W, D), k.reshape(B * H, n, W, D), v.reshape(B * H, n, W, D)
    kprev = F.pad(kb[:, :-1], (0, 0, 0, 0, 1, 0))
    vprev = F.pad(vb[:, :-1], (0, 0, 0, 0, 1, 0))
    kk, vv = torch.cat([kprev, kb], dim=2), torch.cat([vprev, vb], dim=2)
    u = torch.arange(2 * W, device=q.device).unsqueeze(0)
    i = torch.arange(W, device=q.device).unsqueeze(1)
    base = (u > i) & (u <= i + W)
    mask = base.unsqueeze(0).repeat(n, 1, 1)
    mask[0] = mask[0] & (u >= W)  # first block has no previous block
    out = F.scaled_dot_product_attention(qb, kk, vv, attn_mask=mask.unsqueeze(0))
    return out.reshape(B, H, T, D)


def gated_linear_attention_chunked(pq, pk, v, log_beta=None, chunk=LINEAR_CHUNK, eps=1e-6):
    """Exact causal (optionally decaying) linear attention by chunked state scan.
    State: S_t = beta_t S_{t-1} + phi(k_t) v_t^T, z_t = beta_t z_{t-1} + phi(k_t); out_t = phi(q_t)^T S_t / (phi(q_t)^T z_t + eps). beta=1 -> plain linear attention.
    Only [chunk x chunk] intra-chunk matrices are formed (no T x T tensor); the prefix state is carried across chunks."""
    B, H, T, Dk = pq.shape
    Dv = v.shape[-1]
    if log_beta is None:
        log_beta = pq.new_zeros(B, H, T)
    S = pq.new_zeros(B, H, Dk, Dv)
    z = pq.new_zeros(B, H, Dk)
    tril = torch.ones(chunk, chunk, dtype=torch.bool, device=pq.device).tril()
    outs = []
    for c0 in range(0, T, chunk):
        c1 = min(c0 + chunk, T)
        C = c1 - c0
        qc, kc, vc = pq[:, :, c0:c1], pk[:, :, c0:c1], v[:, :, c0:c1]
        cl = torch.cumsum(log_beta[:, :, c0:c1], dim=-1)                       # [B,H,C]
        diff = (cl.unsqueeze(-1) - cl.unsqueeze(-2)).masked_fill(~tril[:C, :C], float("-inf"))
        A = torch.matmul(qc, kc.transpose(-1, -2)) * torch.exp(diff)           # [B,H,C,C] causal, decayed
        e = torch.exp(cl)                                                      # decay of the carried state up to each position
        num = e.unsqueeze(-1) * torch.matmul(qc, S) + torch.matmul(A, vc)
        den = e * (qc * z.unsqueeze(2)).sum(-1) + A.sum(-1)
        outs.append(num / (den.unsqueeze(-1) + eps))
        last = cl[..., -1:]
        w = torch.exp(last - cl).unsqueeze(-1)                                 # [B,H,C,1]
        S = torch.exp(last).unsqueeze(-1) * S + torch.matmul((kc * w).transpose(-1, -2), vc)
        z = torch.exp(last) * z + (kc * w).sum(2)
    return torch.cat(outs, dim=2)


def gated_linear_reference(pq, pk, v, log_beta=None, eps=1e-6):
    """Step-by-step recurrence (slow reference used only in self-tests)."""
    B, H, T, Dk = pq.shape
    S = pq.new_zeros(B, H, Dk, v.shape[-1]); z = pq.new_zeros(B, H, Dk)
    outs = []
    for t in range(T):
        bz = log_beta[:, :, t].exp().unsqueeze(-1) if log_beta is not None else 1.0
        bs = bz.unsqueeze(-1) if log_beta is not None else 1.0
        S = bs * S + pk[:, :, t].unsqueeze(-1) * v[:, :, t].unsqueeze(-2)
        z = bz * z + pk[:, :, t]
        num = torch.matmul(pq[:, :, t].unsqueeze(-2), S).squeeze(-2)
        den = (pq[:, :, t] * z).sum(-1, keepdim=True)
        outs.append(num / (den + eps))
    return torch.stack(outs, 2)


class B3Params(nn.Module):
    """Extra parameters of the B3 intervention (per block): shared feature maps d_h -> d_phi for q,k; retention gate beta and output gate g (one scalar per head)."""
    def __init__(self, d, H, dh, d_phi):
        super().__init__()
        self.phi_q, self.phi_k = nn.Linear(dh, d_phi), nn.Linear(dh, d_phi)
        self.w_beta, self.w_g = nn.Linear(d, H), nn.Linear(d, H)
        nn.init.constant_(self.w_beta.bias, 4.0)  # beta ~ 0.98 at init: long memory


def apply_b3(q, k, v, h, p: B3Params, w_local):
    B, H, T, _ = q.shape
    if T % w_local == 0:
        local = window_attention_blocked(q, k, v, w_local)
    else:
        local = F.scaled_dot_product_attention(q, k, v, attn_mask=get_mask("window", T, H, q.device, W=w_local))
    pq, pk = F.elu(p.phi_q(q)) + 1.0, F.elu(p.phi_k(k)) + 1.0
    log_beta = F.logsigmoid(p.w_beta(h)).transpose(1, 2)
    rec = gated_linear_attention_chunked(pq, pk, v, log_beta)
    g = torch.sigmoid(p.w_g(h)).transpose(1, 2).unsqueeze(-1)
    return g * local + (1.0 - g) * rec


def apply_attention(kind, q, k, v, h=None, b3=None, w_local=None):
    B, H, T, _ = q.shape
    if kind == "dense":
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if kind == "window":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=get_mask("window", T, H, q.device))
    if kind == "dilated":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=get_mask("dilated", T, H, q.device))
    if kind == "linear":
        return gated_linear_attention_chunked(F.elu(q) + 1.0, F.elu(k) + 1.0, v, None)
    if kind == "b3":
        return apply_b3(q, k, v, h, b3, w_local)
    raise ValueError(kind)


@torch.no_grad()
def selftest_ops(device):
    g = torch.Generator(device="cpu").manual_seed(3)
    r = lambda *s: torch.randn(*s, generator=g).to(device)
    q, k, v = r(1, 4, 256, DH), r(1, 4, 256, DH), r(1, 4, 256, DH)
    out = {}
    a = window_attention_blocked(q, k, v, 64)
    b = F.scaled_dot_product_attention(q, k, v, attn_mask=get_mask("window", 256, 4, device))
    out["window_blocked_vs_masked_maxerr"] = float((a - b).abs().max())
    pq, pk = F.elu(r(2, 4, 100, 16)) + 1, F.elu(r(2, 4, 100, 16)) + 1
    vv = r(2, 4, 100, DH)
    lb = F.logsigmoid(r(2, 4, 100) + 2.0)
    out["linear_chunked_vs_recurrence_maxerr"] = float((gated_linear_attention_chunked(pq, pk, vv, None) - gated_linear_reference(pq, pk, vv, None)).abs().max())
    out["gated_chunked_vs_recurrence_maxerr"] = float((gated_linear_attention_chunked(pq, pk, vv, lb) - gated_linear_reference(pq, pk, vv, lb)).abs().max())
    # causality of every operator
    for kind in ("dense", "window", "dilated", "linear"):
        k2, v2 = k.clone(), v.clone(); k2[:, :, 129:] = r(1, 4, 127, DH) * 5; v2[:, :, 129:] = r(1, 4, 127, DH) * 5
        out[f"causal_{kind}_maxchange"] = float((apply_attention(kind, q, k, v)[:, :, :129] - apply_attention(kind, q, k2, v2)[:, :, :129]).abs().max())
    for key, val in out.items():
        assert val < 1e-3, f"operator self-test failed: {key}={val}"
    return out


# =============================================================================== model
def sinusoidal_pe(T, d):
    pos = torch.arange(T).float().unsqueeze(1)
    div = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2).float() / d)
    pe = torch.zeros(T, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class MQARAttention(nn.Module):
    def __init__(self, d, H, kind, b3_cfg=None):
        super().__init__()
        self.H, self.dh, self.kind = H, d // H, kind
        self.q_proj, self.k_proj = nn.Linear(d, d), nn.Linear(d, d)
        self.v_proj, self.o_proj = nn.Linear(d, d), nn.Linear(d, d)
        self.b3, self.w_local = None, None
        if kind == "b3":
            self.b3, self.w_local = B3Params(d, H, self.dh, b3_cfg["d_phi"]), b3_cfg["w_local"]

    def forward(self, x):
        B, T, _ = x.shape
        sp = lambda t: t.view(B, T, self.H, self.dh).transpose(1, 2)
        q, k, v = sp(self.q_proj(x)), sp(self.k_proj(x)), sp(self.v_proj(x))
        o = apply_attention(self.kind, q, k, v, h=x, b3=self.b3, w_local=self.w_local)
        return self.o_proj(o.transpose(1, 2).reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, d, H, ff, kind, b3_cfg):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MQARAttention(d, H, kind, b3_cfg)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class MQARModel(nn.Module):
    def __init__(self, kind, b3_cfg=None, d=MQAR_D, H=MQAR_H, ff=MQAR_FF, n_layers=MQAR_LAYERS, vocab=MQAR_VOCAB, T=MQAR_T):
        super().__init__()
        self.kind = kind
        self.tok = nn.Embedding(vocab, d)
        self.register_buffer("pe", sinusoidal_pe(T, d), persistent=False)
        self.blocks = nn.ModuleList([Block(d, H, ff, kind, b3_cfg) for _ in range(n_layers)])
        self.ln_f, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)

    def set_kind(self, kind):  # test-time operator swap (only among parameter-free variants)
        assert self.kind != "b3" and kind != "b3"
        for b in self.blocks:
            b.attn.kind = kind
        self.kind = kind

    def forward(self, tokens, qpos):
        x = self.tok(tokens) + self.pe[: tokens.shape[1]]
        for b in self.blocks:
            x = b(x)
        x = self.ln_f(x)
        h = torch.gather(x, 1, qpos.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        return self.head(h)  # [B,K,vocab]: classification logits at the K marked query positions only


def count_params(m):
    return sum(p.numel() for p in m.parameters())


# =============================================================================== resources (theory)
def state_bytes_per_layer(kind, b3_cfg=None, T=MQAR_T, H=MQAR_H, dh=DH, nbytes=4):
    kv = lambda n: n * dh * 2 * nbytes  # one head, n cached positions (K and V)
    if kind == "dense": return H * kv(T)
    if kind == "window": return H * kv(64)
    if kind == "dilated": return 2 * kv(64) + 2 * kv(253)  # dilated heads must keep the last 253 positions (offset 252)
    if kind == "linear": return H * (dh * dh + dh) * nbytes
    if kind == "b3": return H * (b3_cfg["d_phi"] * dh + b3_cfg["d_phi"]) * nbytes + H * kv(b3_cfg["w_local"])
    raise ValueError(kind)


def attended_pairs(kind, b3_cfg=None, T=MQAR_T, H=MQAR_H):
    i = np.arange(T)
    win = lambda W: int(np.minimum(i + 1, W).sum())
    dil = int((np.minimum(i, 252) // 4 + 1).sum())
    chunk_pairs = (T // LINEAR_CHUNK) * LINEAR_CHUNK * (LINEAR_CHUNK + 1) // 2
    if kind == "dense": ex, mean_pos = H * T * (T + 1) // 2, (T + 1) / 2
    elif kind == "window": ex, mean_pos = H * win(64), win(64) / T
    elif kind == "dilated": ex, mean_pos = 2 * win(64) + 2 * dil, (2 * win(64) + 2 * dil) / (H * T)
    elif kind == "linear": ex, mean_pos = H * chunk_pairs, (T + 1) / 2  # explicit pairs = intra-chunk only; all prefix positions reachable via state
    elif kind == "b3": ex, mean_pos = H * (win(b3_cfg["w_local"]) + chunk_pairs), (T + 1) / 2
    return dict(explicit_pairs_per_layer=int(ex), mean_accessible_positions_per_query=float(mean_pos),
                max_accessible_positions=int({"dense": T, "window": 64, "dilated": 253, "linear": T, "b3": T}[kind]))


def theory_table(b3_cfg):
    rows = []
    base = count_params(MQARModel("dense"))
    for kind in ("dense", "window", "dilated", "linear", "b3"):
        m = MQARModel(kind, b3_cfg)
        rows.append(dict(kind=kind, T=MQAR_T, params=count_params(m), state_bytes_per_layer_fp32=state_bytes_per_layer(kind, b3_cfg), **attended_pairs(kind, b3_cfg),
                         receptive_field_2layers=(2 * 63 if kind == "window" else MQAR_T - 1),
                         param_ratio_vs_dense=count_params(m) / base))
    return rows


def check_b3_budget(b3_cfg, comparator):
    base = count_params(MQARModel("dense"))
    b3 = count_params(MQARModel("b3", b3_cfg))
    assert abs(b3 - base) / base <= 0.05, f"B3 params {b3} not within 5% of baseline {base}"
    comp = state_bytes_per_layer("linear" if comparator == "linear" else "window")
    mine = state_bytes_per_layer("b3", b3_cfg)
    assert mine <= comp, f"B3 state {mine} B exceeds comparator ({comparator}) {comp} B"
    return dict(comparator=comparator, comparator_state_bytes_per_layer=comp, b3_state_bytes_per_layer=mine,
                b3_recurrent_bytes=4 * (b3_cfg["d_phi"] * DH + b3_cfg["d_phi"]) * 4, b3_local_buffer_bytes=MQAR_H * b3_cfg["w_local"] * DH * 2 * 4,
                dense_params=base, b3_params=b3, param_ratio=b3 / base, w_local=b3_cfg["w_local"], d_phi=b3_cfg["d_phi"],
                requested_user_config_w32_dphi24_bytes=state_bytes_per_layer("b3", dict(w_local=32, d_phi=24)),
                note="State = fp32 recurrent (S,z) + fp32 local K/V ring buffer. (W_local=32,d_phi=24) needs 45,440 B > 16,896 B (linear comparator), hence the preset.")


# =============================================================================== training / evaluation
def lr_mult(step0, cfg=TRAIN_CFG, total=None):
    total = total or cfg["updates"]
    if step0 < cfg["warmup"]:
        return (step0 + 1) / cfg["warmup"]
    frac = min(1.0, (step0 - cfg["warmup"]) / max(1, total - cfg["warmup"]))
    return 1.0 - (1.0 - cfg["final_lr_frac"]) * frac


@torch.no_grad()
def evaluate(model, ds, device, bs=256):
    model.eval()
    n = ds["tokens"].shape[0]
    corr, losses = [], []
    for i in range(0, n, bs):
        tok, qp, an = (ds[k][i:i + bs].to(device) for k in ("tokens", "qpos", "ans"))
        logits = model(tok, qp)
        corr.append((logits.argmax(-1) == an).cpu())
        losses.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), an.reshape(-1), reduction="none").view(an.shape).cpu())
    return torch.cat(corr).numpy(), torch.cat(losses).numpy()


def summarize(correct, loss, dist):
    c, l, d = correct.reshape(-1), loss.reshape(-1), dist.reshape(-1)
    out = dict(acc=float(c.mean()), loss=float(l.mean()), n_queries=int(c.size), bins={})
    for a, b in DIST_BINS:
        m = (d >= a) & (d < b)
        out["bins"][f"[{a},{b})"] = dict(n=int(m.sum()), acc=float(c[m].mean()) if m.any() else None, loss=float(l[m].mean()) if m.any() else None)
    return out


def eval_cells(model, sets, device):
    res = {}
    for (K, regime), ds in sorted(sets.items()):
        c, l = evaluate(model, ds, device)
        res[f"K{K}_{regime}"] = summarize(c, l, ds["dist"].numpy())
    model.train()
    return res


RUN_SPECS = [dict(name="dense_mixed", kind="dense", regime="mixed", Ks=(4, 8, 16)),
             dict(name="dense_near", kind="dense", regime="near", Ks=(16,)),
             dict(name="window_near", kind="window", regime="near", Ks=(4, 8, 16)),
             dict(name="window_mixed", kind="window", regime="mixed", Ks=(16,)),
             dict(name="linear_mixed", kind="linear", regime="mixed", Ks=(4, 8, 16)),
             dict(name="dilated_mixed", kind="dilated", regime="mixed", Ks=(4, 16)),
             dict(name="b3_mixed", kind="b3", regime="mixed", Ks=(16,))]


def train_one(spec, K, seed, cfg: ModeCfg, pool, dev_sets, test_sets, device, b3_cfg, paths: Paths):
    updates = cfg.b_updates
    set_seed(seed)
    model = MQARModel(spec["kind"], b3_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN_CFG["peak_lr"], weight_decay=TRAIN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_mult(s, TRAIN_CFG, updates))
    N = pool["tokens"].shape[0]
    bs = TRAIN_CFG["batch"]
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(seed)).to(device)
    curve, train_loss, run_loss = [], [], torch.zeros((), device=device)
    t0 = time.time()
    model.train()
    for step in range(1, updates + 1):
        start = ((step - 1) * bs) % N
        idx = perm[start:start + bs]
        tok, qp, an = pool["tokens"][idx].long(), pool["qpos"][idx].long(), pool["ans"][idx].long()
        logits = model(tok, qp)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), an.reshape(-1))  # supervised only at the K query positions
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CFG["clip"])
        opt.step(); sched.step()
        run_loss += loss.detach()
        if step % 50 == 0 or step == updates:
            n = 50 if step % 50 == 0 else step % 50
            train_loss.append((step, float(run_loss) / n)); run_loss.zero_()
        if step in cfg.b_ckpts:
            curve.append(dict(update=step, lr=sched.get_last_lr()[0], dev=eval_cells(model, dev_sets, device)))
            print(f"[B] {spec['name']} K={K} seed={seed} step {step}: dev mixed acc @K={K} = {curve[-1]['dev'][f'K{K}_mixed']['acc']:.3f}  ({time.time() - t0:.0f}s)")
    train_seconds = time.time() - t0
    test = eval_cells(model, test_sets, device)
    res = dict(name=spec["name"], kind=spec["kind"], K=K, train_regime=spec["regime"], seed=seed, updates=updates, params=count_params(model),
               state_bytes_per_layer_fp32=state_bytes_per_layer(spec["kind"], b3_cfg), curve=curve, train_loss=train_loss, test=test, train_seconds=train_seconds,
               receptive_field_2layers=(126 if spec["kind"] == "window" else None), chance_label_space=1 / 64, chance_in_context=1 / K,
               ms_per_update=1e3 * train_seconds / updates)
    if spec["kind"] == "dense":  # isolation control: impose the W=64 mask at test time only
        model.set_kind("window")
        res["test_window_mask_only"] = eval_cells(model, test_sets, device)
        model.set_kind("dense")
    torch.save(model.state_dict(), paths.ckpt_b / f"{spec['name']}_K{K}_s{seed}_final.pt")
    return res


B3_PREDICTION = (
    "PRE-REGISTERED PREDICTION (written before any B3 training/evaluation). Hypothesis: sliding-window (W=64) attention solves near recall but has a 126-position "
    "receptive field in 2 layers, so far recall stays at chance; ELU+1 linear attention reaches far positions but suffers interference when K=16 key/value pairs share a "
    "32x32 state. B3 (gated exact local window + decaying compressed recurrent state, state bytes <= linear comparator) should therefore (i) beat window on far queries "
    "(>> 1/64), (ii) match or beat linear on near queries because the exact local path handles the most recent tokens, and (iii) NOT exceed dense attention. Under the "
    "matched byte budget the local window is short and d_phi < d_h, so far accuracy may be at or below linear attention; improvement over linear is therefore NOT guaranteed.")


def inference_sweep(Ts, reps, device, b3_cfg):
    import gc
    from part_a_attention import _timed, _peak
    rows, H, B = [], MQAR_H, 2
    b3p = B3Params(MQAR_D, H, DH, b3_cfg["d_phi"]).to(device)
    for T in Ts:
        g = torch.Generator(device="cpu").manual_seed(REF_SEED + T)
        q, k, v = [torch.randn(B, H, T, DH, generator=g).to(device) for _ in range(3)]
        h = torch.randn(B, T, MQAR_D, generator=g).to(device)
        impls = {
            "dense_sdpa_causal": (lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), "fused/SDPA causal (no explicit mask)"),
            "window64_dense_mask": (lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=get_mask("window", T, H, device)), "MASKED DENSE: bool [T,T] mask, O(T^2) work/memory"),
            "window64_blocked_banded": (lambda: window_attention_blocked(q, k, v, 64), "block-banded exact window, O(T*W)"),
            "dilated_dense_mask": (lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=get_mask("dilated", T, H, device)), "MASKED DENSE: bool [1,4,T,T] mask, O(T^2) work/memory"),
            "linear_elu1_chunked_state": (lambda: gated_linear_attention_chunked(F.elu(q) + 1, F.elu(k) + 1, v, None), "TRUE recurrent state: 64-token chunk scan, O(1) state, no TxT tensor"),
            "b3_gated_local_recurrent": (lambda: apply_b3(q, k, v, h, b3p, b3_cfg["w_local"]), "banded local window + TRUE recurrent decaying state (chunk scan)"),
        }
        for name, (fn, how) in impls.items():
            row = dict(T=T, impl=name, execution=how, status="ok", reps=reps)
            try:
                with torch.no_grad():
                    row["ms_mean"], row["ms_std"] = _timed(fn, reps, 2)
                    row["peak_alloc_MB"], row["peak_reserved_MB"] = _peak(fn)
            except torch.cuda.OutOfMemoryError:
                row["status"] = "OOM"
            gc.collect(); torch.cuda.empty_cache()
            rows.append(row)
            print(f"[B] sweep T={T} {name}: {row.get('ms_mean', float('nan')):.2f} ms {row['status']}")
        _MASKS.clear(); torch.cuda.empty_cache()
    return rows


# =============================================================================== driver
def run_part_b(cfg: ModeCfg, paths: Paths, device="cuda", b3_preset="linear", force=False):
    b3_cfg = B3_PRESETS[b3_preset]
    save_json(selftest_ops(device), paths.part_b / "operator_selftests.json")
    save_json(verify_invariants(paths), paths.part_b / "mqar_invariants.json")
    budget = check_b3_budget(b3_cfg, "linear" if b3_preset == "linear" else "window64")
    save_json(budget, paths.part_b / "b3_budget_check.json")
    save_json(dict(prediction=B3_PREDICTION, written_at=time.strftime("%Y-%m-%d %H:%M:%S"), selection_rule=(
        "No hyper-parameter search: (W_local, d_phi) fixed by the state-byte arithmetic in b3_budget_check.json; checkpoint = final update (no early stopping); "
        "the development split is used only for learning curves; final-test is evaluated once at the final checkpoint.")), paths.part_b / "b3_prediction.json")
    save_json(dict(b3_cfg=b3_cfg, preset=b3_preset, theory_T256=theory_table(b3_cfg)), paths.part_b / "theory_T256.json")
    dev_sets, _ = load_split(paths.data_dir / MQAR_DEV_FILE)
    test_sets, _ = load_split(paths.data_dir / MQAR_TEST_FILE)
    runs = [(s, K) for s in RUN_SPECS for K in s["Ks"]]
    if cfg.b_smoke_runs is not None:
        wanted = set(cfg.b_smoke_runs)
        runs = [(s, K) for s, K in runs if (s["name"], K) in wanted]
    pools = {}
    for s, K in runs:
        if (K, s["regime"]) not in pools:
            p = build_pool(paths, K, s["regime"], cfg.b_pool)
            pools[(K, s["regime"])] = {k: v.to(device) for k, v in p.items()}
    results = []
    for s, K in runs:
        for seed in cfg.b_seeds:
            f = paths.runs_b / f"{s['name']}_K{K}_s{seed}.json"
            if f.exists() and not force:
                print(f"[B] skip existing {f.name}")
                results.append(load_json(f)); continue
            res = train_one(s, K, seed, cfg, pools[(K, s["regime"])], dev_sets, test_sets, device, b3_cfg, paths)
            save_json(res, f)
            results.append(res)
    gate = [dict(run=f"{r['name']}_K{r['K']}_s{r['seed']}", test_mixed_acc=r["test"][f"K{r['K']}_mixed"]["acc"], chance=1 / 64) for r in results if r["name"] == "dense_mixed"]
    save_json(dict(dense_gate=gate, note="Interpret other mechanisms only if the dense mixed-regime runs learn (accuracy >> 1/64)."), paths.part_b / "dense_gate.json")
    save_json(inference_sweep(cfg.b_sweep_T, cfg.b_sweep_reps, device, b3_cfg), paths.part_b / "inference_sweep.json")
    return results
