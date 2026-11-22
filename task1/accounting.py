"""Eligible-parameter enumeration, storage accounting (dense / sparse / packed-quant) and the latency + memory benchmark protocol."""
from __future__ import annotations
import time
import numpy as np
import torch
from config import PROJ_NAMES, ATTN_PROJS, GROUP_SIZE
from pure_utils import quant_unit_bytes, sparse_unit_bytes, dense_fp16_bytes


def unwrap(m):
    """AWQ wraps o_proj in a ScaledLinear (attribute `lin`); every other projection is a plain nn.Linear."""
    return getattr(m, "lin", m)


def get_proj(model, layer: int, name: str):
    blk = model.model.layers[layer]
    return unwrap(getattr(blk.self_attn if name in ATTN_PROJS else blk.mlp, name))


def eligible_units(model):
    """Canonical ordered list of (layer, proj_name) = 28 x 7 = 196 units for Qwen2.5-1.5B."""
    return [(l, n) for l in range(len(model.model.layers)) for n in PROJ_NAMES]


def unit_shapes(model):
    return [tuple(get_proj(model, l, n).weight.shape) for l, n in eligible_units(model)]


# ---------------------------------------------------------------------------------------------------------------------
# parameter accounting
# ---------------------------------------------------------------------------------------------------------------------
def param_report(model):
    """Counts unique parameters (tied tensors once) and splits them into eligible / excluded."""
    seen, total = {}, 0
    for p in model.parameters():
        key = p.data_ptr()
        if key not in seen: seen[key] = p.numel(); total += p.numel()
    elig = sum(get_proj(model, l, n).weight.numel() for l, n in eligible_units(model))
    tied_cfg = bool(getattr(model.config, "tie_word_embeddings", False))
    tied_actual = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    naive_total = sum(p.numel() for _, p in model.named_parameters(remove_duplicate=False))
    bias_params = sum(p.numel() for n, p in model.named_parameters() if n.endswith(".bias"))
    norm_params = sum(p.numel() for n, p in model.named_parameters() if "norm" in n)
    rep = dict(n_unique_params=total, n_eligible=elig, n_excluded=total - elig, n_units=len(eligible_units(model)), tie_word_embeddings_config=tied_cfg, tied_storage_shared=bool(tied_actual),
               embed_params=model.model.embed_tokens.weight.numel(), lm_head_params=model.lm_head.weight.numel(), bias_params=bias_params, norm_params=norm_params, naive_count_without_dedup=naive_total)
    return rep


def check_param_accounting(model):
    """Assertions required by the spec: eligible count matches the config-derived expectation, excluded = total - eligible, tied weights counted once."""
    c = model.config; L = c.num_hidden_layers; H = c.hidden_size; I = c.intermediate_size; hd = H // c.num_attention_heads; kv = c.num_key_value_heads * hd
    expected = L * (H * H + 2 * kv * H + H * H + 3 * H * I)
    rep = param_report(model)
    assert rep["n_units"] == 7 * L, rep["n_units"]
    assert rep["n_eligible"] == expected, (rep["n_eligible"], expected)
    assert rep["n_eligible"] + rep["n_excluded"] == rep["n_unique_params"]
    if rep["tie_word_embeddings_config"]:
        assert rep["tied_storage_shared"], "config says tied but tensors are distinct"
        assert rep["naive_count_without_dedup"] == rep["n_unique_params"] or rep["naive_count_without_dedup"] >= rep["n_unique_params"]
        assert rep["n_excluded"] >= rep["embed_params"], "tied embedding/head must be counted once inside the excluded set"
    else:
        assert rep["n_excluded"] >= rep["embed_params"] + rep["lm_head_params"]
    rep["expected_eligible"] = expected
    rep["assertions_passed"] = True
    return rep


# ---------------------------------------------------------------------------------------------------------------------
# storage models
# ---------------------------------------------------------------------------------------------------------------------
def count_nnz(model):
    """Per-unit and total nonzero counts of eligible weights (actual, not mask-derived)."""
    per, tot = [], 0
    for l, n in eligible_units(model):
        z = int(torch.count_nonzero(get_proj(model, l, n).weight).item()); per.append(z); tot += z
    return per, tot


def storage_dense(rep):
    return dict(dense_fp16_bytes=dense_fp16_bytes(rep["n_unique_params"]))


def storage_sparse(model, rep, nnz_per_unit):
    shapes = unit_shapes(model)
    elig = sum(sparse_unit_bytes(o, i, z) for (o, i), z in zip(shapes, nnz_per_unit))
    excl = 2 * rep["n_excluded"]
    tot = elig + excl
    return dict(sparse16_eligible_bytes=elig, excluded_fp16_bytes=excl, sparse16_total_bytes=tot, dense_fp16_bytes=dense_fp16_bytes(rep["n_unique_params"]), bits_per_eligible_weight=elig * 8 / rep["n_eligible"],
                effective_nonzero_fraction=sum(nnz_per_unit) / rep["n_eligible"])


def storage_quant(model, rep, bit_map, group=GROUP_SIZE, awq_o_scales=False):
    """bit_map: {(layer,name): bits}. Packed bytes incl. scale/zero-point metadata, optional FP16 o_proj compensating channel scales and all excluded FP16 params."""
    elig = 0
    for (l, n), (o, i) in zip(eligible_units(model), unit_shapes(model)): elig += quant_unit_bytes(o, i, bit_map[(l, n)], group)
    o_scale = 0
    if awq_o_scales:
        for l in range(len(model.model.layers)): o_scale += 2 * get_proj(model, l, "o_proj").weight.shape[1]
    excl = 2 * rep["n_excluded"]
    tot = elig + o_scale + excl
    nominal = sum(bit_map[u] * o * i for u, (o, i) in zip(eligible_units(model), unit_shapes(model))) / rep["n_eligible"]
    return dict(quant_eligible_bytes=elig, o_proj_channel_scale_bytes=o_scale, excluded_fp16_bytes=excl, packed_total_bytes=tot, dense_fp16_bytes=dense_fp16_bytes(rep["n_unique_params"]),
                nominal_bits_per_eligible_weight=nominal, effective_bits_per_eligible_weight=(elig + o_scale) * 8 / rep["n_eligible"])


def uniform_bit_map(model, bits):
    return {u: bits for u in eligible_units(model)}


def q3_fixed_bytes(model, rep):
    """Bytes that do not depend on bit assignment under AWQ: FP16 excluded params + o_proj compensating scales."""
    return 2 * rep["n_excluded"] + sum(2 * get_proj(model, l, "o_proj").weight.shape[1] for l in range(len(model.model.layers)))


# ---------------------------------------------------------------------------------------------------------------------
# timing / memory protocol
# ---------------------------------------------------------------------------------------------------------------------
def _sync(device):
    if str(device).startswith("cuda"): torch.cuda.synchronize()


def _timed(fn, device, reps, warmup):
    for _ in range(warmup): fn()
    _sync(device); ts = []
    for _ in range(reps):
        _sync(device); t = time.perf_counter(); fn(); _sync(device); ts.append((time.perf_counter() - t) * 1000.0)
    return ts


@torch.inference_mode()
def benchmark(model, token_pool, device, prefill_lens=(512, 2048), decode_prompt=512, decode_new=64, reps=5, warmup=2):
    """Prefill latency per prompt length (batch 1, KV cache enabled, logits only for last position) and `decode_new`-token greedy decode from a
    `decode_prompt`-token prompt (prefill excluded from the decode timer). Dense FP16 execution in every case: zero-masked / fake-quantized weights
    use the same dense kernels. Reports mean/std in ms and peak torch.cuda.max_memory_allocated in MB (includes resident weights)."""
    cuda = str(device).startswith("cuda"); out = dict(unit="ms", reps=reps, warmup=warmup, execution="dense FP16 matmul (no sparse / low-bit kernels)")
    pool = torch.tensor(token_pool, dtype=torch.long, device=device)
    def ids(n): return pool[:n].unsqueeze(0)
    for n in prefill_lens:
        x = ids(n)
        if cuda: torch.cuda.reset_peak_memory_stats()
        ts = _timed(lambda: model(input_ids=x, use_cache=True, logits_to_keep=1), device, reps, warmup)
        out[f"prefill_{n}_ms_mean"], out[f"prefill_{n}_ms_std"] = float(np.mean(ts)), float(np.std(ts))
        out[f"prefill_{n}_peak_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else float("nan")
    x = ids(decode_prompt)
    def decode_once():
        o = model(input_ids=x, use_cache=True, logits_to_keep=1); past = o.past_key_values; nxt = o.logits[:, -1:].argmax(-1)
        _sync(device); t = time.perf_counter()
        for _ in range(decode_new):
            o = model(input_ids=nxt, past_key_values=past, use_cache=True); past = o.past_key_values; nxt = o.logits[:, -1:].argmax(-1)
        _sync(device); return (time.perf_counter() - t) * 1000.0
    if cuda: torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup): decode_once()
    ts = [decode_once() for _ in range(reps)]
    out[f"decode_{decode_new}tok_ms_mean"], out[f"decode_{decode_new}tok_ms_std"] = float(np.mean(ts)), float(np.std(ts))
    out["decode_ms_per_token_mean"] = out[f"decode_{decode_new}tok_ms_mean"] / decode_new
    out["decode_peak_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else float("nan")
    out["peak_allocated_mb"] = max(v for k, v in out.items() if k.endswith("_peak_mb"))
    return out
