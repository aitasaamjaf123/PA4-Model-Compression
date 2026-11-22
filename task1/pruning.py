"""P1 magnitude, P2 Wanda, P3 non-uniform (OWL outlier sensitivity + linear allocation) and the 2:4 structured diagnostic.
All variants use per-output-row ranking; only the number of zeroed weights per row (and the score) differs."""
from __future__ import annotations
import math
import numpy as np
import torch
from config import INPUT_KEY, S_MIN, S_MAX
from accounting import eligible_units, get_proj
from pure_utils import allocate_p3


def col_norm(stats, l, name, device):
    return stats[l][INPUT_KEY[name]]["norm"].to(device).float()


def sample_X(stats, l, name, device):
    return stats[l][INPUT_KEY[name]]["X"].to(device).float()


def zero_mask(score, k_vec):
    """Boolean mask (True = set to zero): in each row the k_vec[row] lowest-scoring entries. Stable sort makes ties deterministic."""
    order = torch.argsort(score, dim=1, stable=True); ranks = torch.argsort(order, dim=1)
    return ranks < k_vec[:, None]


def mask_24(score):
    """2:4 pattern: in each contiguous group of 4 input channels keep the 2 highest scores (zero the 2 lowest)."""
    o, i = score.shape; assert i % 4 == 0
    g = score.reshape(o, i // 4, 4); order = torch.argsort(g, dim=-1, stable=True); ranks = torch.argsort(order, dim=-1)
    return (ranks < 2).reshape(o, i)


def rel_out_err(X, W_full, W_removed):
    """||X (W - W_hat)^T||_F / ||X W^T||_F on the stored calibration-token sample (input activations of the unmodified model)."""
    num = torch.linalg.vector_norm(X @ W_removed.T); den = torch.linalg.vector_norm(X @ W_full.T)
    return float((num / den.clamp_min(1e-12)).item())


def _score(Wf, method, norm):
    return Wf.abs() if method == "mag" else Wf.abs() * norm[None, :]


@torch.no_grad()
def apply_pruning(model, stats, method, device, k_fn=None, s=None, structured24=False):
    """method in {'mag','wanda'}. Uniform: k = floor(s*in) per row. Non-uniform: k_fn(unit_index, out, in) -> per-row LongTensor. Returns per-unit info."""
    info = {}
    for u, (l, n) in enumerate(eligible_units(model)):
        W = get_proj(model, l, n).weight; Wf = W.float(); o, i = Wf.shape
        score = _score(Wf, method, col_norm(stats, l, n, device))
        if structured24: m = mask_24(score)
        else:
            k_vec = k_fn(u, o, i) if k_fn is not None else torch.full((o,), int(math.floor(s * i + 1e-9)), dtype=torch.long, device=device)
            m = zero_mask(score, k_vec)
        removed = Wf.masked_fill(~m, 0.0)
        err = rel_out_err(sample_X(stats, l, n, device), Wf, removed)
        W.masked_fill_(m, 0.0)
        info[f"{l}.{n}"] = dict(zeros=int(m.sum().item()), numel=W.numel(), rel_err=err)
        del Wf, score, m, removed
    return info


# ---------------------------------------------------------------------------------------------------------------------
# score distribution / sensitivity statistics (needed by P3 and by RQ1 appendix analyses)
# ---------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def wanda_score_statistics(model, stats, device, Ms=(3, 5, 7), overlap_sparsity=0.5):
    """Per-projection Wanda-score distribution summary: mean/std/quantiles, outlier ratio D(M) = fraction of scores > M * mean, and the overlap between
    the magnitude and Wanda masks at `overlap_sparsity` (|mag ∩ wanda| / |mag|). Also correlation between |W| and the column norm."""
    out = []
    for l, n in eligible_units(model):
        Wf = get_proj(model, l, n).weight.float(); norm = col_norm(stats, l, n, device); S = Wf.abs() * norm[None, :]; mean = S.mean()
        qs = torch.quantile(S.flatten()[:: max(1, S.numel() // 2_000_000)], torch.tensor([0.5, 0.9, 0.99, 0.999], device=device))
        D = {str(M): float((S > M * mean).float().mean().item()) for M in Ms}
        k = int(math.floor(overlap_sparsity * Wf.shape[1])); kv = torch.full((Wf.shape[0],), k, dtype=torch.long, device=device)
        mm, mw = zero_mask(Wf.abs(), kv), zero_mask(S, kv); overlap = float((mm & mw).sum().item() / max(1, mm.sum().item()))
        a = Wf.abs().mean(0); corr = float(torch.corrcoef(torch.stack([a, norm]))[0, 1].item())
        out.append(dict(layer=l, proj=n, score_mean=float(mean.item()), score_std=float(S.std().item()), q50=float(qs[0]), q90=float(qs[1]), q99=float(qs[2]), q999=float(qs[3]), D=D, mag_wanda_overlap_50=overlap, colmag_vs_actnorm_corr=corr,
                        act_norm_mean=float(norm.mean().item()), act_norm_max_over_mean=float((norm.max() / norm.mean()).item())))
        del Wf, S
    return out


def p3_allocation(D_by_unit, outs, ins, s_target, lam):
    """D_by_unit: outlier ratios D_l (one per unit). Thin wrapper over the torch-free allocator."""
    return allocate_p3(D_by_unit, outs, ins, s_target, lam, S_MIN, S_MAX)


def p3_k_fn(alloc, device):
    ks, ex = alloc["k"], alloc["extra"]
    def fn(u, o, i):
        k = torch.full((o,), int(ks[u]), dtype=torch.long, device=device)
        if ex[u] > 0: k[: ex[u]] += 1   # first `extra` rows get one more zero -> exact integer-weight budget match
        return k
    return fn


def tune_p3(model, stats, score_stats, shapes, s_target, grid_M, grid_lam, dev_nll_fn, restore_fn, device):
    """Select (M, lambda) by development-set NLL ONLY. Every grid point is logged (also the unsuccessful ones). Returns (best, log)."""
    outs = [s[0] for s in shapes]; ins = [s[1] for s in shapes]; log = []
    for M in grid_M:
        D = [r["D"][str(M)] for r in score_stats]
        for lam in grid_lam:
            alloc = p3_allocation(D, outs, ins, s_target, lam); restore_fn()
            apply_pruning(model, stats, "wanda", device, k_fn=p3_k_fn(alloc, device))
            nll = dev_nll_fn(); log.append(dict(M=M, lam=lam, dev_nll=nll, s_eff_min=min(alloc["s_eff"]), s_eff_max=max(alloc["s_eff"])))
    best = min(log, key=lambda r: r["dev_nll"] if np.isfinite(r["dev_nll"]) else float("inf"))
    return best, log
