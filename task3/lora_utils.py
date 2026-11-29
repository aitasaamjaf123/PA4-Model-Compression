"""Self-contained LoRA (r=8, alpha=16, no dropout) for Qwen2 attention projections + exact weight merging.

Why custom: avoids PEFT/transformers==4.57.1 version coupling, and ``merge_and_unload`` returns a plain
``Qwen2ForCausalLM`` (identical execution path / zero wrapper overhead to the base model).
Adapters are FP32 master weights on top of an FP16 frozen backbone; delta = (x A^T) B^T * (alpha / r).
"""
from __future__ import annotations
import math, time, types
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int, seed: int, name: str = ''):
        super().__init__()
        self.base, self.r, self.alpha, self.scale, self.lora_name = base, r, alpha, alpha / r, name
        out_f, in_f = base.weight.shape; dev = base.weight.device
        g = torch.Generator(device='cpu').manual_seed(seed + (hash_name(name) % 1_000_003))
        bound = 1.0 / math.sqrt(in_f)    # == kaiming_uniform_(a=sqrt(5)) bound for a [r, in_f] matrix
        self.A = nn.Parameter(((torch.rand(r, in_f, generator=g) * 2 - 1) * bound).to(device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=dev, dtype=torch.float32))
        for p in self.base.parameters(): p.requires_grad_(False)

    def forward(self, x):
        y = self.base(x)
        d = F.linear(F.linear(x.to(self.A.dtype), self.A), self.B) * self.scale   # under autocast this runs in FP16, grads reach FP32 params
        return y + d.to(y.dtype)

    @torch.no_grad()
    def merged_weight(self):
        return (self.base.weight.float() + self.scale * (self.B.float() @ self.A.float())).to(self.base.weight.dtype)


def hash_name(s: str) -> int:
    h = 0
    for ch in s: h = (h * 131 + ord(ch)) % 2_147_483_647
    return h


def inject_lora(model, r=8, alpha=16, targets=('q_proj', 'k_proj', 'v_proj', 'o_proj'), seed=0):
    """Freeze the backbone and wrap every target projection in all decoder layers. Same seed -> identical init."""
    for p in model.parameters(): p.requires_grad_(False)
    n = 0
    for lname, layer in enumerate(model.model.layers):
        for t in targets:
            parent = layer.self_attn; base = getattr(parent, t)
            setattr(parent, t, LoRALinear(base, r, alpha, seed, name=f'{lname}.{t}')); n += 1
    model.merge_and_unload = types.MethodType(lambda self: merge_and_unload(self), model)
    model._lora_count = n
    return model


def lora_modules(model):
    return {f'{i}.{t}': getattr(layer.self_attn, t) for i, layer in enumerate(model.model.layers) for t in ('q_proj', 'k_proj', 'v_proj', 'o_proj') if isinstance(getattr(layer.self_attn, t), LoRALinear)}


def lora_parameters(model):
    return [p for m in lora_modules(model).values() for p in (m.A, m.B)]


def count_params(model):
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad); tot = sum(p.numel() for p in model.parameters())
    return dict(trainable_lora=tr, frozen_base=tot - tr, total=tot)


def lora_state(model):
    return {k: dict(A=m.A.detach().cpu().clone(), B=m.B.detach().cpu().clone()) for k, m in lora_modules(model).items()}


def load_lora_state(model, state):
    for k, m in lora_modules(model).items():
        m.A.data.copy_(state[k]['A'].to(m.A.device)); m.B.data.copy_(state[k]['B'].to(m.B.device))


@torch.no_grad()
def merge_and_unload(model):
    """In-place: W <- W + (alpha/r) B A (FP32 accumulate, FP16 store); replace wrappers by the plain nn.Linear; return a standard Qwen2ForCausalLM."""
    for i, layer in enumerate(model.model.layers):
        for t in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            m = getattr(layer.self_attn, t)
            if isinstance(m, LoRALinear):
                m.base.weight.data.copy_(m.merged_weight()); setattr(layer.self_attn, t, m.base)
    if hasattr(model, 'merge_and_unload'): del model.merge_and_unload
    return model


@torch.no_grad()
def merge_state_into_base(base_model, state, r=8, alpha=16):
    """Merge a saved adapter state into a *fresh* FP16 backbone (the checkpoint used for all speed benchmarks). Returns merge seconds."""
    torch.cuda.synchronize(); t0 = time.perf_counter(); scale = alpha / r
    for i, layer in enumerate(base_model.model.layers):
        for t in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            lin = getattr(layer.self_attn, t); s = state[f'{i}.{t}']
            delta = scale * (s['B'].to(lin.weight.device).float() @ s['A'].to(lin.weight.device).float())
            lin.weight.data.copy_((lin.weight.float() + delta).to(lin.weight.dtype))
    torch.cuda.synchronize(); return time.perf_counter() - t0


@torch.no_grad()
def merged_vs_unmerged_diff(unmerged, merged, id_lists, atol=1e-2, rtol=1e-2):
    """Max |logit| difference (and probability difference) of an unmerged LoRA model vs its merged FP16 counterpart."""
    dev = next(merged.parameters()).device; md = pd = 0.0; ok = True
    for ids in id_lists:
        x = torch.tensor([ids], device=dev)
        a = unmerged(input_ids=x).logits.float(); b = merged(input_ids=x).logits.float()
        md = max(md, (a - b).abs().max().item()); pd = max(pd, (a.softmax(-1) - b.softmax(-1)).abs().max().item())
        ok &= bool(torch.allclose(a, b, atol=atol, rtol=rtol))
    return dict(max_abs_logit_diff=md, max_abs_prob_diff=pd, within_tol=ok, atol=atol, rtol=rtol, strict_lt_atol=bool(md < atol))
