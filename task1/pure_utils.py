"""Torch-free helpers (stdlib + numpy only): byte accounting formulas, bit packing, P3 sparsity allocation,
Q3 greedy knapsack, and paired bootstrap. Kept separate so they can be unit-tested without a GPU."""
from __future__ import annotations
import math
import numpy as np


# ---------------------------------------------------------------------------------------------------------------------
# storage formulas
# ---------------------------------------------------------------------------------------------------------------------
def quant_unit_bytes(out_f: int, in_f: int, bits: int, group: int = 128) -> int:
    """Packed bytes of one quantized matrix: per (row, group) ceil(group*bits/8) payload bytes + 2B FP16 scale + 2B FP16 zero-point.
    in_f is zero-padded up to a multiple of `group`; each group's payload is byte-aligned."""
    n_groups = math.ceil(in_f / group)
    return out_f * n_groups * (math.ceil(group * bits / 8) + 4)


def sparse_unit_bytes(out_f: int, in_f: int, nnz: int) -> int:
    """Unstructured 16-bit sparse format: 1 mask bit per weight (padded to whole bytes per matrix) + 16 bits per nonzero."""
    return math.ceil(out_f * in_f / 8) + 2 * int(nnz)


def dense_fp16_bytes(n_params: int) -> int:
    return 2 * int(n_params)


# ---------------------------------------------------------------------------------------------------------------------
# bit packing (used for the serialization round-trip test that backs the byte formula)
# ---------------------------------------------------------------------------------------------------------------------
def pack_groups(q: np.ndarray, bits: int) -> np.ndarray:
    """q: uint array [..., G] with values < 2**bits. Returns uint8 array [..., ceil(G*bits/8)] (little-endian bit stream per group)."""
    q = np.asarray(q).astype(np.uint16)
    g = q.shape[-1]
    shifts = np.arange(bits, dtype=np.uint16)
    bit_arr = ((q[..., None] >> shifts) & 1).astype(np.uint8).reshape(*q.shape[:-1], g * bits)
    return np.packbits(bit_arr, axis=-1, bitorder="little")


def unpack_groups(packed: np.ndarray, bits: int, g: int) -> np.ndarray:
    bit_arr = np.unpackbits(packed, axis=-1, bitorder="little")[..., : g * bits].reshape(*packed.shape[:-1], g, bits).astype(np.uint16)
    return (bit_arr << np.arange(bits, dtype=np.uint16)).sum(-1).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------------
# P3: OWL-style outlier-ratio -> per-projection sparsity with exact zero-count matching
# ---------------------------------------------------------------------------------------------------------------------
def uniform_zero_count(outs, ins, s_target: float) -> int:
    """Total zeroed eligible weights of uniform per-row pruning (P1/P2): sum_l out_l * floor(s * in_l)."""
    return int(sum(int(o) * int(math.floor(s_target * i + 1e-9)) for o, i in zip(outs, ins)))


def p3_raw_sparsity(D, s_target: float, lam: float, eps: float = 1e-8):
    D = np.asarray(D, dtype=np.float64)
    return s_target - lam * (D - D.mean()) / (D.max() - D.min() + eps)


def allocate_p3(D, outs, ins, s_target: float, lam: float, lo: float = 0.10, hi: float = 0.85):
    """Linear outlier allocation then exact budget matching.
    Per-row integer zero counts k_l (floor(s_l*in_l), clipped to [ceil(lo*in), floor(hi*in)]); a shift delta is bisected so that the total
    is the largest value <= Z (Z = uniform P1/P2 zero count); the residual is spread over the least-sensitive units (lowest D) first by whole-row
    increments (k_l += 1 costs out_l weights) and finally by `extra_l` rows pruned with k_l+1 so that the total equals Z exactly."""
    outs = np.asarray(outs, dtype=np.int64); ins = np.asarray(ins, dtype=np.int64); D = np.asarray(D, dtype=np.float64)
    n = len(D)
    Z = uniform_zero_count(outs, ins, s_target)
    raw = p3_raw_sparsity(D, s_target, lam)
    k_lo = np.ceil(lo * ins - 1e-9).astype(np.int64); k_hi = np.floor(hi * ins + 1e-9).astype(np.int64)

    def ks(delta):
        return np.clip(np.floor((raw + delta) * ins + 1e-9).astype(np.int64), k_lo, k_hi)

    lo_d, hi_d = -1.0, 1.0
    if int((outs * ks(lo_d)).sum()) > Z: raise ValueError("Budget infeasible: even minimum sparsity exceeds the target zero count")
    if int((outs * ks(hi_d)).sum()) < Z: raise ValueError("Budget infeasible: even maximum sparsity is below the target zero count")
    for _ in range(80):
        mid = 0.5 * (lo_d + hi_d)
        if int((outs * ks(mid)).sum()) <= Z: lo_d = mid
        else: hi_d = mid
    k = ks(lo_d); extra = np.zeros(n, dtype=np.int64)
    r = Z - int((outs * k).sum())
    order = np.argsort(D, kind="stable")  # least sensitive (fewest outliers) first
    progressed = True
    while r > 0 and progressed:
        progressed = False
        for u in order:
            if k[u] < k_hi[u] and r >= outs[u]:
                k[u] += 1; r -= int(outs[u]); progressed = True
    if r > 0:
        for u in order:
            if k[u] < k_hi[u] and r < outs[u]:
                extra[u] = r; r = 0; break
    if r != 0: raise RuntimeError(f"Could not place remainder of {r} zeros")
    total = int((outs * k + extra).sum())
    assert total == Z, (total, Z)
    s_eff = (outs * k + extra) / (outs * ins)
    assert s_eff.min() >= lo - 1e-6 and s_eff.max() <= hi + 1e-6, (s_eff.min(), s_eff.max())
    return dict(k=k.tolist(), extra=extra.tolist(), s_eff=s_eff.tolist(), raw=raw.tolist(), delta=lo_d, total_zeros=total, target_zeros=Z)


# ---------------------------------------------------------------------------------------------------------------------
# Q3: greedy marginal distortion-per-byte knapsack
# ---------------------------------------------------------------------------------------------------------------------
def greedy_bit_allocation(E, outs, ins, budget_bytes: int, fixed_bytes: int, bits_allowed=(2, 3, 4, 8), group: int = 128):
    """E[u][b] = calibration output squared error of unit u at b bits. Start at min bits everywhere, repeatedly apply the upgrade (to any higher
    allowed width that still fits the budget) with the largest (E_cur - E_new) / delta_bytes. Returns bit list, total bytes and the trajectory."""
    bits_allowed = tuple(sorted(bits_allowed)); n = len(outs)
    ub = lambda u, b: quant_unit_bytes(int(outs[u]), int(ins[u]), b, group)
    cur = [bits_allowed[0]] * n
    total = fixed_bytes + sum(ub(u, cur[u]) for u in range(n))
    if total > budget_bytes: raise ValueError(f"Budget {budget_bytes} smaller than the all-{bits_allowed[0]}-bit model {total}")
    traj = []
    while True:
        best = None
        for u in range(n):
            for b2 in bits_allowed:
                if b2 <= cur[u]: continue
                dB = ub(u, b2) - ub(u, cur[u])
                if total + dB > budget_bytes: continue
                dE = E[u][cur[u]] - E[u][b2]
                if not np.isfinite(dE) or dE <= 0: continue
                ratio = dE / dB
                if best is None or ratio > best[0]: best = (ratio, u, b2, dB, dE)
        if best is None: break
        _, u, b2, dB, dE = best
        traj.append(dict(unit=u, from_bits=cur[u], to_bits=b2, delta_bytes=dB, delta_err=float(dE), ratio=float(best[0]), total_bytes=total + dB))
        cur[u] = b2; total += dB
    return dict(bits=cur, total_bytes=total, trajectory=traj)


# ---------------------------------------------------------------------------------------------------------------------
# paired bootstrap
# ---------------------------------------------------------------------------------------------------------------------
def _ci(x, alpha=0.05):
    return [float(np.quantile(x, alpha / 2)), float(np.quantile(x, 1 - alpha / 2))]


def bootstrap_ppl(nll_a, nll_b, cnt, n_boot=2000, seed=6304):
    """Paired bootstrap over whole evaluation windows. nll_*: per-window summed NLL; cnt: scored tokens per window (identical for both models).
    Each resample recomputes pooled token NLL = sum nll / sum cnt before exponentiating. Returns point estimates and 95% percentile CIs for A, B and A-B."""
    nll_a, nll_b, cnt = (np.asarray(x, dtype=np.float64) for x in (nll_a, nll_b, cnt))
    n = len(cnt); rng = np.random.default_rng(seed); idx = rng.integers(0, n, size=(n_boot, n))
    ca = cnt[idx].sum(1)
    na, nb = nll_a[idx].sum(1) / ca, nll_b[idx].sum(1) / ca
    pa, pb = np.exp(np.minimum(na, 700)), np.exp(np.minimum(nb, 700))
    pt_a, pt_b = nll_a.sum() / cnt.sum(), nll_b.sum() / cnt.sum()
    f = lambda pt, bs, ci: dict(point=float(pt), ci=_ci(ci))
    return dict(nll_a=f(pt_a, na, na), nll_b=f(pt_b, nb, nb), nll_diff=f(pt_a - pt_b, na - nb, na - nb),
                ppl_a=f(math.exp(min(pt_a, 700)), pa, pa), ppl_b=f(math.exp(min(pt_b, 700)), pb, pb), ppl_diff=f(math.exp(min(pt_a, 700)) - math.exp(min(pt_b, 700)), pa - pb, pa - pb), n_windows=int(n), n_boot=n_boot)


def bootstrap_acc(correct_a, correct_b, n_boot=2000, seed=6304):
    """Paired bootstrap over examples for accuracy-like 0/1 arrays. Returns point and 95% CI for A, B, A-B."""
    a, b = np.asarray(correct_a, dtype=np.float64), np.asarray(correct_b, dtype=np.float64)
    n = len(a); rng = np.random.default_rng(seed); idx = rng.integers(0, n, size=(n_boot, n))
    ma, mb = a[idx].mean(1), b[idx].mean(1)
    return dict(a=dict(point=float(a.mean()), ci=_ci(ma)), b=dict(point=float(b.mean()), ci=_ci(mb)), diff=dict(point=float(a.mean() - b.mean()), ci=_ci(ma - mb)), n=int(n), n_boot=n_boot)
