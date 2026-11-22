"""Part A: exact causal attention operators.
A1 dense (explicit QK^T, stable softmax), A2 online-softmax tiled (Python reference, NOT a fused kernel), A3 PyTorch SDPA.
Reference for all errors = dense attention computed in FP32 on the *same dtype-rounded inputs* (so the error isolates compute precision)."""
from __future__ import annotations
import gc, math, time
import numpy as np
import torch
import torch.nn.functional as F
from config import REF_SEED, Paths, ModeCfg, save_json

DTYPES = {"fp16": torch.float16, "fp32": torch.float32}
NEG_INF = float("-inf")


def _acc_dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


# --------------------------------------------------------------------------- A1
def dense_causal_attention(q, k, v, mask=None):
    """Materialises the full L x L score matrix. Scores are formed in the input dtype, the softmax is computed in FP32 (FP64 for FP64 inputs).
    mask: optional bool [L,Lk] (True = may attend). Fully masked rows return 0 (no NaN), implemented without dividing by a zero normaliser."""
    acc = _acc_dtype(q)
    L, Lk = q.shape[-2], k.shape[-2]
    if mask is None:
        mask = torch.ones(L, Lk, dtype=torch.bool, device=q.device).tril(Lk - L)
    s = torch.matmul(q, k.transpose(-1, -2)).to(acc) * (1.0 / math.sqrt(q.shape[-1]))
    s = s.masked_fill(~mask, NEG_INF)
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    p = torch.exp(s - m)
    l = p.sum(-1, keepdim=True)
    p = p / torch.where(l > 0, l, torch.ones_like(l))
    return torch.matmul(p.to(v.dtype), v)


# --------------------------------------------------------------------------- A2
def tiled_causal_attention(q, k, v, block_q=128, block_k=128):
    """Exact blockwise causal attention with online softmax (running max m, normaliser l, unnormalised accumulator o).
    Only [block_q x block_k] score tiles are formed in the forward pass. With autograd the Python loop stores per-tile intermediates for backward,
    so training memory is again O(L^2): this is NOT a fused FlashAttention kernel."""
    B, H, L, d = q.shape
    acc = _acc_dtype(q)
    scale = 1.0 / math.sqrt(d)
    ar = torch.arange(L, device=q.device)
    outs = []
    for i0 in range(0, L, block_q):
        i1 = min(i0 + block_q, L)
        qi = q[:, :, i0:i1]
        nq = i1 - i0
        m = torch.full((B, H, nq, 1), NEG_INF, device=q.device, dtype=acc)
        l = torch.zeros((B, H, nq, 1), device=q.device, dtype=acc)
        o = torch.zeros((B, H, nq, d), device=q.device, dtype=acc)
        for j0 in range(0, i1, block_k):
            j1 = min(j0 + block_k, i1)
            s = torch.matmul(qi, k[:, :, j0:j1].transpose(-1, -2)).to(acc) * scale
            if j1 - 1 > i0:  # tile contains entries above the diagonal
                keep = ar[j0:j1].unsqueeze(0) <= ar[i0:i1].unsqueeze(1)
                s = s.masked_fill(~keep, NEG_INF)
            m_new = torch.maximum(m, s.amax(-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m - m_safe)                      # e^{m-m'}
            p = torch.exp(s - m_safe)                          # e^{s_j-m'}
            l = alpha * l + p.sum(-1, keepdim=True)            # l' = e^{m-m'} l + sum_j e^{s_j-m'}
            o = alpha * o + torch.matmul(p, v[:, :, j0:j1].to(acc))  # o' = e^{m-m'} o + sum_j e^{s_j-m'} V_j
            m = m_new
        outs.append((o / torch.where(l > 0, l, torch.ones_like(l))).to(q.dtype))
    return torch.cat(outs, dim=2)


# --------------------------------------------------------------------------- A3
def sdpa_causal(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


METHODS = {"dense": dense_causal_attention, "tiled": lambda q, k, v: tiled_causal_attention(q, k, v, 128, 128),
           "tiled_64": lambda q, k, v: tiled_causal_attention(q, k, v, 64, 64), "sdpa": sdpa_causal}


def detect_sdpa_backend(q, k, v):
    """Which SDPA backend PyTorch actually dispatches (profiler-based: the aten op name reveals the choice)."""
    from torch.profiler import profile, ProfilerActivity
    with torch.no_grad():
        F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.cuda.synchronize()
    names = " | ".join(e.key.lower() for e in prof.key_averages())
    if "flash" in names: return "FLASH_ATTENTION"
    if "efficient_attention" in names or "mem_eff" in names or "fmha" in names: return "EFFICIENT_ATTENTION"
    if "cudnn" in names: return "CUDNN_ATTENTION"
    return "MATH"


def sdpa_backend_support(device, dtype, L=1024, B=2, H=4, d=64):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    table = {}
    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
        be = getattr(SDPBackend, name, None)
        if be is None:
            table[name] = {"forward": "unavailable in this torch build", "forward_backward": "unavailable in this torch build"}
            continue
        row = {}
        for mode in ("forward", "forward_backward"):
            try:
                q, k, v = [torch.randn(B, H, L, d, device=device, dtype=dtype, requires_grad=(mode == "forward_backward")) for _ in range(3)]
                with sdpa_kernel(be):
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    if mode == "forward_backward":
                        out.sum().backward()
                torch.cuda.synchronize()
                row[mode] = "supported"
            except Exception as e:  # noqa
                row[mode] = "unsupported: " + str(e).strip().splitlines()[0][:140]
        table[name] = row
    return table


# --------------------------------------------------------------------------- benchmarking helpers
def make_inputs(L, dtype, device, B=2, H=4, d=64):
    g = torch.Generator(device="cpu").manual_seed(REF_SEED + L)
    q, k, v, go = [torch.randn(B, H, L, d, generator=g) for _ in range(4)]
    cast = lambda t: t.to(device=device, dtype=dtype)
    return cast(q), cast(k), cast(v), go  # go stays on CPU in fp32 until needed


def _timed(fn, reps, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.mean(ts)), float(np.std(ts))


def _peak(fn):
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20


def _err(a, b):
    d = (a.float() - b.float()).abs()
    return float(d.max()), float(d.mean())


def run_condition(method, L, dtype_name, reps, warmup, device, ref_max_len=4096, B=2, H=4, d=64):
    dtype, fn = DTYPES[dtype_name], METHODS[method]
    row = dict(method=method, L=L, dtype=dtype_name, status="ok", reps=reps, sdpa_backend=None)
    q0, k0, v0, go = make_inputs(L, dtype, device, B, H, d)
    try:  # ---- forward only
        with torch.no_grad():
            row["fwd_ms_mean"], row["fwd_ms_std"] = _timed(lambda: fn(q0, k0, v0), reps, warmup)
            row["fwd_peak_alloc_MB"], row["fwd_peak_reserved_MB"] = _peak(lambda: fn(q0, k0, v0))
            if method == "sdpa":
                row["sdpa_backend"] = detect_sdpa_backend(q0, k0, v0)
    except torch.cuda.OutOfMemoryError:
        row["status"] = "OOM_forward"; gc.collect(); torch.cuda.empty_cache()
        return row
    q, k, v = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0)]
    gob = go.to(device=device, dtype=dtype)

    def fb():
        q.grad = k.grad = v.grad = None
        out = fn(q, k, v)
        out.backward(gob)

    try:  # ---- forward + backward
        row["fwdbwd_ms_mean"], row["fwdbwd_ms_std"] = _timed(fb, reps, warmup)
        row["fwdbwd_peak_alloc_MB"], row["fwdbwd_peak_reserved_MB"] = _peak(fb)
        # ---- numerical agreement with the dense FP32 reference
        q.grad = k.grad = v.grad = None
        out = fn(q, k, v); out.backward(gob)
        got = (out.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach())
        if L <= ref_max_len:
            qr, kr, vr = [t.detach().float().requires_grad_(True) for t in (q0, k0, v0)]
            outr = dense_causal_attention(qr, kr, vr)
            outr.backward(gob.float())
            ref = (outr.detach(), qr.grad, kr.grad, vr.grad)
            for nm, a, b in zip(("out", "dq", "dk", "dv"), got, ref):
                row[f"{nm}_err_max"], row[f"{nm}_err_mean"] = _err(a, b)
            del qr, kr, vr, outr, ref
        else:
            row["ref_note"] = f"dense FP32 reference skipped for L>{ref_max_len} (infeasible/OOM-prone)"
        del out, got
    except torch.cuda.OutOfMemoryError:
        row["status"] = "OOM_backward"
    gc.collect(); torch.cuda.empty_cache()
    return row


# --------------------------------------------------------------------------- correctness tests
@torch.no_grad()
def causality_tests(device, L=512):
    res = []
    for dtype_name, dtype in DTYPES.items():
        q, k, v, _ = make_inputs(L, dtype, device)
        i0 = L // 2
        g = torch.Generator(device="cpu").manual_seed(1)
        k2, v2 = k.clone(), v.clone()
        k2[:, :, i0 + 1:] = (torch.randn(k2[:, :, i0 + 1:].shape, generator=g) * 10).to(device=device, dtype=dtype)
        v2[:, :, i0 + 1:] = (torch.randn(v2[:, :, i0 + 1:].shape, generator=g) * 10).to(device=device, dtype=dtype)
        for name in ("dense", "tiled", "tiled_64", "sdpa"):
            fn = METHODS[name]
            change = float((fn(q, k, v)[:, :, : i0 + 1].float() - fn(q, k2, v2)[:, :, : i0 + 1].float()).abs().max())
            res.append(dict(method=name, dtype=dtype_name, L=L, perturbed_from=i0 + 1, max_change_at_positions_le_i=change, passed=change <= (1e-6 if name != "sdpa" else 1e-3)))
    return res


def edge_case_tests(device):
    out = {}
    L, d = 256, 64
    g = torch.Generator(device="cpu").manual_seed(7)
    q = (torch.randn(2, 4, L, d, generator=g) * 7.0).to(device)   # raw scores ~ N(0, 49)  -> |s| up to ~ +-50 and beyond
    k = (torch.randn(2, 4, L, d, generator=g) * 7.0).to(device)
    v = torch.randn(2, 4, L, d, generator=g).to(device)
    ref = dense_causal_attention(q.double(), k.double(), v.double())
    ext = {}
    for name in ("dense", "tiled", "tiled_64", "sdpa"):
        o = METHODS[name](q, k, v)
        ext[name] = dict(max_abs_err_vs_fp64=float((o.double() - ref).abs().max()), has_nan=bool(torch.isnan(o).any()), has_inf=bool(torch.isinf(o).any()))
    out["extreme_scores_fp32"] = dict(score_abs_max=float((torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d)).abs().max()), results=ext)
    # all-masked row safety
    qs, ks, vs = [torch.randn(1, 2, 16, d, device=device, requires_grad=True) for _ in range(3)]
    mask = torch.ones(16, 16, dtype=torch.bool, device=device).tril(); mask[5, :] = False
    o = dense_causal_attention(qs, ks, vs, mask); o.sum().backward()
    out["all_masked_row_dense"] = dict(row5_abs_max=float(o[:, :, 5].abs().max()), has_nan=bool(torch.isnan(o).any()),
                                      grads_finite=bool(all(torch.isfinite(t.grad).all() for t in (qs, ks, vs))))
    try:
        o2 = F.scaled_dot_product_attention(qs.detach(), ks.detach(), vs.detach(), attn_mask=mask)
        out["all_masked_row_sdpa"] = dict(has_nan=bool(torch.isnan(o2[:, :, 5]).any()), note="PyTorch SDPA behaviour for a fully masked row (reported, not corrected)")
    except Exception as e:
        out["all_masked_row_sdpa"] = dict(error=str(e)[:200])
    return out


# --------------------------------------------------------------------------- driver
def run_part_a(cfg: ModeCfg, paths: Paths, device="cuda"):
    out_dir = paths.part_a
    print("[A] correctness tests");
    caus = causality_tests(device)
    for r in caus:
        if r["method"] in ("dense", "tiled", "tiled_64"):
            assert r["passed"], f"causality violated: {r}"
    save_json(caus, out_dir / "causality.json")
    save_json(edge_case_tests(device), out_dir / "edge_cases.json")
    backends = {dt: sdpa_backend_support(device, DTYPES[dt]) for dt in DTYPES}
    save_json(backends, out_dir / "backend_support.json")
    rows = []
    for dtype_name in ("fp16", "fp32"):
        for L in cfg.a_lengths:
            methods = ["dense", "tiled", "sdpa"] + (["tiled_64"] if L <= 4096 else [])
            for m in methods:
                print(f"[A] {m} L={L} {dtype_name}")
                rows.append(run_condition(m, L, dtype_name, cfg.a_reps, cfg.a_warmup, device))
                save_json(rows, out_dir / "results.json")
    save_json(dict(tile_note="'tiled' = 128x128 tiles (primary), 'tiled_64' = 64x64 tiles (ablation).",
                   backward_note="Tiled backward = PyTorch autograd through a Python loop: it stores per-tile intermediates, so it is not a fused FlashAttention kernel.",
                   reference="dense FP32 on the same dtype-rounded inputs; FP16 candidate backward uses the FP16-rounded upstream gradient, reference uses its FP32 upcast."),
              out_dir / "notes.json")
    return rows
