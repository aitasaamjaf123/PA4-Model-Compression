"""Q1 uniform group-wise asymmetric weight-only PTQ, Q2 AWQ-style activation-aware scaling (+ inverse-scale folding), and the machinery shared with Q3.

Quantizer (identical for Q1/Q2/Q3): groups of G=128 consecutive input columns per output row (zero-padded if in % G != 0), w_min/w_max per group,
s = max((w_max-w_min)/(2^b-1), 2^-24) stored in FP16, z = clip(round(-w_min/s), 0, 2^b-1) stored as an integer, q = clip(round(w/s)+z, 0, 2^b-1),
w_hat = s*(q-z) stored as FP16. Rounding is round-half-to-even (torch.round). The 1e-8 floor of the spec is raised to 2^-24 (smallest positive FP16
subnormal) because 1e-8 underflows to 0 when the scale is stored in FP16.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import AWQ_GROUPS, AWQ_ALPHA_GRID, GROUP_SIZE, INPUT_KEY
from accounting import eligible_units, get_proj
from pure_utils import quant_unit_bytes

SCALE_FLOOR = 2.0 ** -24


class ScaledLinear(nn.Module):
    """o_proj under AWQ: out = lin(x * inv_s). `lin.weight` holds Q(W diag(s)); `inv_s` (FP16, d_in values) is the explicit compensating channel scale
    that cannot be folded into v_proj because of grouped-query attention (it is counted in the packed-byte budget)."""
    def __init__(self, lin, inv_s):
        super().__init__(); self.lin = lin; self.register_buffer("inv_s", inv_s)
    def forward(self, x): return self.lin(x * self.inv_s)


# ---------------------------------------------------------------------------------------------------------------------
# quantizer
# ---------------------------------------------------------------------------------------------------------------------
def quantize_groupwise(W, bits, group=GROUP_SIZE):
    """W: float tensor [out, in]. Returns (W_hat float32 [out,in] (values representable in FP16), scale fp16 [out,ng], zero_point uint8 [out,ng], q uint8 [out,ng,G])."""
    o, i = W.shape; pad = (-i) % group; Wp = F.pad(W.float(), (0, pad)) if pad else W.float()
    Wg = Wp.reshape(o, -1, group); wmin, wmax = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True); qmax = float(2 ** bits - 1)
    scale = ((wmax - wmin) / qmax).clamp_min(SCALE_FLOOR).half().float().clamp_min(SCALE_FLOOR)
    zp = torch.clamp(torch.round(-wmin / scale), 0, qmax)
    q = torch.clamp(torch.round(Wg / scale) + zp, 0, qmax)
    deq = (scale * (q - zp)).half().float()
    return deq.reshape(o, -1)[:, :i], scale.squeeze(-1).half(), zp.squeeze(-1).to(torch.uint8), q.to(torch.uint8)


def fake_quant(W, bits, group=GROUP_SIZE):
    return quantize_groupwise(W, bits, group)[0]


def serialize_check(W, bits, group=GROUP_SIZE):
    """Pack the integers with the byte-aligned per-group bit stream and verify the byte count equals the accounting formula and the round trip is lossless."""
    from pure_utils import pack_groups, unpack_groups
    _, s, z, q = quantize_groupwise(W, bits, group); qn = q.cpu().numpy(); packed = pack_groups(qn, bits)
    total = packed.nbytes + s.numel() * 2 + z.numel() * 2   # zero-point is stored as FP16-sized (2B) metadata field per the accounting convention
    assert total == quant_unit_bytes(W.shape[0], W.shape[1], bits, group), (total, quant_unit_bytes(W.shape[0], W.shape[1], bits, group))
    assert (unpack_groups(packed, bits, group) == qn).all()
    return dict(bits=bits, packed_payload_bytes=int(packed.nbytes), metadata_bytes=int(s.numel() * 4), total_bytes=int(total), roundtrip_ok=True)


def _X(stats, l, name, device):
    return stats[l][INPUT_KEY[name]]["X"].to(device).float()


# ---------------------------------------------------------------------------------------------------------------------
# Q1
# ---------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def apply_q1(model, stats, bit_map, device, group=GROUP_SIZE):
    """Plain group-wise PTQ with per-unit bits (uniform for Q1). Returns per-unit calibration output error info."""
    info = {}
    for (l, n) in eligible_units(model):
        W = get_proj(model, l, n).weight; Wf = W.float(); Wq = fake_quant(Wf, bit_map[(l, n)], group); X = _X(stats, l, n, device)
        ref = X @ Wf.T; err = (X @ Wq.T - ref)
        info[f"{l}.{n}"] = dict(bits=bit_map[(l, n)], rel_err=float((torch.linalg.vector_norm(err) / torch.linalg.vector_norm(ref).clamp_min(1e-12)).item()), sq_err=float(err.pow(2).sum().item()))
        W.copy_(Wq.half())
    return info


# ---------------------------------------------------------------------------------------------------------------------
# AWQ-style scale search
# ---------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def search_scales(Ws, X, s_x, bits_list, group=GROUP_SIZE, alphas=AWQ_ALPHA_GRID):
    """Grid search over alpha: s = s_x^alpha / sqrt(max * min), minimising sum_i ||W_i X^T - Q_b(W_i diag(s)) (X/s)^T||_F^2 over the projections that share this input.
    alpha = 0 reproduces Q1 (s = 1), so the searched error never exceeds the Q1 error on the calibration sample."""
    refs = [X @ W.T for W in Ws]; sx = s_x.clamp_min(1e-5); best = None; trace = []
    for a in alphas:
        sa = sx.pow(a); s = (sa / torch.sqrt(sa.max() * sa.min())).clamp(1e-4, 1e4); Xs = X / s[None, :]; errs = []
        for W, b, ref in zip(Ws, bits_list, refs):
            Wq = fake_quant(W * s[None, :], b, group); errs.append(float((Xs @ Wq.T - ref).pow(2).sum().item()))
        tot = float(sum(errs)); trace.append(dict(alpha=a, total_sq_err=tot))
        if best is None or tot < best["total"]: best = dict(alpha=a, s=s.clone(), errs=errs, total=tot)
    best["ref_sq"] = [float(r.pow(2).sum().item()) for r in refs]; best["trace"] = trace
    return best


@torch.no_grad()
def rescale_identity_check(Ws, X, s, n_tokens=512):
    """Spec check: before rounding, (W diag(s)) (diag(s)^-1 X) == W X within rtol=atol=1e-2 (FP32 arithmetic)."""
    Xs = X[:n_tokens]; worst = 0.0
    for W in Ws:
        a = Xs @ W.T; b = (Xs / s[None, :]) @ (W * s[None, :]).T
        assert torch.allclose(a, b, rtol=1e-2, atol=1e-2), "AWQ rescaling does not preserve the output before rounding"
        worst = max(worst, float(((a - b).abs().max() / a.abs().max().clamp_min(1e-12)).item()))
    return worst


class AWQSearchMemo(dict):
    """Memoises group searches keyed by (layer, group, bits-tuple) so Q2 / Q3 sensitivity / Q3 builds do not repeat identical searches."""


@torch.no_grad()
def awq_group(model, stats, l, gname, members, key, bits, device, memo, group=GROUP_SIZE):
    mk = (l, gname, tuple(bits))
    if mk in memo: return memo[mk]
    Ws = [get_proj(model, l, m).weight.float() for m in members]; X = stats[l][key]["X"].to(device).float(); sx = stats[l][key]["mean_abs"].to(device).float()
    res = search_scales(Ws, X, sx, list(bits), group); res["identity_check_rel"] = rescale_identity_check(Ws, X, res["s"])
    res["s"] = res["s"].cpu(); res["rel_err"] = [math.sqrt(e / max(r, 1e-30)) for e, r in zip(res["errs"], res["ref_sq"])]
    memo[mk] = res; del Ws, X
    return res


@torch.no_grad()
def awq_sensitivity(model, stats, device, bits_set, memo, group=GROUP_SIZE):
    """Q3 sensitivity table: E[(l,name)][b] = sum-squared calibration output error of the AWQ-quantized projection at b bits (members of a scale group
    share a bit width in this probe). Uses exactly the Q2 search + quantizer."""
    E = {u: {} for u in eligible_units(model)}
    for l in range(len(model.model.layers)):
        for gname, members, key in AWQ_GROUPS:
            for b in bits_set:
                r = awq_group(model, stats, l, gname, members, key, [b] * len(members), device, memo, group)
                for m, e, a in zip(members, r["errs"], [r["alpha"]] * len(members)): E[(l, m)][b] = e
    return E


@torch.no_grad()
def build_awq(model, stats, bit_map, device, memo, group=GROUP_SIZE, quantize=True):
    """Apply AWQ-style scaling + quantization with per-unit bit widths (uniform for Q2).
    Scales (searched on the ORIGINAL weights/activations, per layer):  s_attn (shared by q,k,v) -> folded into input_layernorm.weight (1/s),
    s_mlp (shared by gate,up) -> post_attention_layernorm.weight (1/s), s_down -> up_proj output rows (1/s), s_o -> explicit FP16 channel scale on o_proj input.
    quantize=False performs only the full-precision rescale + fold (used for the equivalence check)."""
    info = {}; layers = model.model.layers; nonfinite = 0
    for l, blk in enumerate(layers):
        S = {}
        for gname, members, key in AWQ_GROUPS:
            r = awq_group(model, stats, l, gname, members, key, [bit_map[(l, m)] for m in members], device, memo, group); S[gname] = r["s"].to(device)
            for m, e in zip(members, r["rel_err"]): info[f"{l}.{m}"] = dict(bits=bit_map[(l, m)], rel_err=e, alpha=r["alpha"], rescale_check_rel=r["identity_check_rel"])
        qd = (lambda W, b: fake_quant(W, b, group)) if quantize else (lambda W, b: W.half().float())
        blk.input_layernorm.weight.copy_((blk.input_layernorm.weight.float() / S["qkv"]).half())
        blk.post_attention_layernorm.weight.copy_((blk.post_attention_layernorm.weight.float() / S["gateup"]).half())
        for m in ("q_proj", "k_proj", "v_proj"):
            W = get_proj(model, l, m).weight; W.copy_(qd(W.float() * S["qkv"][None, :], bit_map[(l, m)]).half())
        g = get_proj(model, l, "gate_proj").weight; g.copy_(qd(g.float() * S["gateup"][None, :], bit_map[(l, "gate_proj")]).half())
        u = get_proj(model, l, "up_proj").weight; u.copy_(qd((u.float() * S["gateup"][None, :]) / S["down"][:, None], bit_map[(l, "up_proj")]).half())
        d = get_proj(model, l, "down_proj").weight; d.copy_(qd(d.float() * S["down"][None, :], bit_map[(l, "down_proj")]).half())
        o_lin = get_proj(model, l, "o_proj"); o_lin.weight.copy_(qd(o_lin.weight.float() * S["o"][None, :], bit_map[(l, "o_proj")]).half())
        if not hasattr(blk.self_attn.o_proj, "lin"): blk.self_attn.o_proj = ScaledLinear(o_lin, (1.0 / S["o"]).half())
        for m in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"): nonfinite += int((~torch.isfinite(get_proj(model, l, m).weight)).sum().item())
        nonfinite += int((~torch.isfinite(blk.input_layernorm.weight)).sum().item()) + int((~torch.isfinite(blk.post_attention_layernorm.weight)).sum().item())
    info["_nonfinite_values"] = nonfinite
    return info


@torch.no_grad()
def awq_equivalence_check(model, stats, bit_map, device, memo, probe_ids, restore_fn, group=GROUP_SIZE):
    """Model-level check: full-precision rescale + inverse-scale folding (no rounding) must leave the logits unchanged up to FP16 rounding."""
    ids = torch.tensor([probe_ids], dtype=torch.long, device=device); ref = model(input_ids=ids).logits.float()
    build_awq(model, stats, bit_map, device, memo, group, quantize=False); out = model(input_ids=ids).logits.float()
    rel = float(((out - ref).abs().max() / ref.abs().max().clamp_min(1e-12)).item()); ok = bool(torch.isfinite(out).all().item()) and rel < 0.1
    restore_fn()
    return dict(max_abs_logit_diff_over_max_logit=rel, logits_finite=bool(torch.isfinite(out).all().item()), passed=ok, tolerance=0.1)
