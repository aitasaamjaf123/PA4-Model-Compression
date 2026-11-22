"""Task 1 driver: baseline -> P1/P2/P3/2:4 -> Q1/Q2/Q3, with per-condition JSON checkpoints (resumable).

Usage (from the repo root):
    python task1/run_task1.py --data_dir ../atml-pa4-datasets            # full run
    python task1/run_task1.py --data_dir ../atml-pa4-datasets --smoke    # tiny end-to-end check, writes results/task1_smoke
"""
from __future__ import annotations
import argparse, csv, json, random, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from config import Task1Config
from accounting import (check_param_accounting, count_nnz, eligible_units, unit_shapes, storage_sparse, storage_quant, storage_dense, uniform_bit_map, q3_fixed_bytes, benchmark, get_proj)
import eval_utils as E
import pruning as P
import quantization as Q
import pure_utils as pu

REPO_ROOT = Path(__file__).resolve().parents[1]


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def _default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, torch.Tensor): return o.tolist()
    if isinstance(o, tuple): return list(o)
    raise TypeError(type(o))


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f: json.dump(obj, f, default=_default)


def read_json(path):
    with open(path) as f: return json.load(f)


def sync(dev):
    if str(dev).startswith("cuda"): torch.cuda.synchronize()


class Runner:
    def __init__(self, cfg: Task1Config):
        self.cfg = cfg; self.dev = cfg.device; self.R = cfg.results_path
        for d in ("conditions", "artifacts", "figures", "tables"): (self.R / d).mkdir(parents=True, exist_ok=True)
        self.overheads = read_json(self.R / "artifacts/overheads.json") if (self.R / "artifacts/overheads.json").exists() else {}

    # ------------------------------------------------------------------------------------------------------------- setup
    def setup(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import transformers
        cfg = self.cfg; seed_all(cfg.seed)
        if cfg.device.startswith("cuda") and not torch.cuda.is_available(): print("CUDA not available, falling back to CPU (very slow)"); self.dev = cfg.device = "cpu"
        rev = E.model_revision(cfg.data_path)
        self.tok = AutoTokenizer.from_pretrained(cfg.model_id, revision=rev)
        self.model = AutoModelForCausalLM.from_pretrained(cfg.model_id, revision=rev, torch_dtype=torch.float16, attn_implementation="sdpa").to(self.dev).eval()
        for p in self.model.parameters(): p.requires_grad_(False)
        self.rev = rev or getattr(self.model.config, "_commit_hash", None)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        self.orig_state = {n: p.detach().cpu().clone() for n, p in self.model.named_parameters()}
        env = dict(model_id=cfg.model_id, revision=self.rev, revision_source="data/local_source_revisions.json" if rev else "from_pretrained commit hash (lock file not found)", tokenizer_class=type(self.tok).__name__, vocab_size=len(self.tok), model_vocab_size=self.model.config.vocab_size,
                   torch=torch.__version__, transformers=transformers.__version__, huggingface_hub=__import__("huggingface_hub").__version__, cuda=torch.version.cuda, device=(torch.cuda.get_device_name(0) if self.dev.startswith("cuda") else "cpu"),
                   dtype=C.DTYPE_NAME, attn_backend=getattr(self.model.config, "_attn_implementation", "sdpa"),
                   sdpa_kernels_enabled=dict(flash=torch.backends.cuda.flash_sdp_enabled(), mem_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(), math=torch.backends.cuda.math_sdp_enabled()) if torch.cuda.is_available() else {},
                   seed=cfg.seed, hellaswag_format=E.HS_FORMAT, config=cfg.to_dict(), smoke=cfg.smoke)
        write_json(self.R / "task1_env.json", env); print(json.dumps({k: env[k] for k in ("revision", "tokenizer_class", "vocab_size", "torch", "transformers", "device", "attn_backend")}), flush=True)
        self.data = E.load_task1_data(cfg); write_json(self.R / "artifacts/manifest_ids.json", self.data["ids"])
        self.hs_items = E.prepare_hellaswag(self.data["hs_raw"], self.tok)
        self.qual_idx = sorted(random.Random(cfg.seed).sample(range(min(cfg.hs_diag_n, len(self.hs_items))), min(C.HS_QUALITATIVE_N, len(self.hs_items))))
        write_json(self.R / "artifacts/qualitative_hellaswag_indices.json", dict(indices=self.qual_idx, orders=[self.hs_items[i]["order"] for i in self.qual_idx]))
        self.rep = check_param_accounting(self.model); write_json(self.R / "artifacts/param_report.json", self.rep); print("param accounting OK:", {k: self.rep[k] for k in ("n_unique_params", "n_eligible", "n_excluded", "tie_word_embeddings_config")}, flush=True)
        self.shapes = unit_shapes(self.model); self.units = eligible_units(self.model)
        self.pool = [t for s in self.data["calib"][:max(4, 1)] for t in s][: max(cfg.prefill_lens + (cfg.decode_prompt,))]
        assert len(self.pool) >= max(cfg.prefill_lens + (cfg.decode_prompt,)), "not enough calibration tokens for the timing prompts"
        t = time.perf_counter(); self.stats = E.capture_calibration(self.model, self.data["calib"], self.dev, cfg.cal_tokens_per_seq, cfg.seed); sync(self.dev)
        self.overheads["calibration_capture_s"] = time.perf_counter() - t; print(f"calibration captured over {len(self.data['calib'])} seqs in {self.overheads['calibration_capture_s']:.1f}s", flush=True)
        rt = {}
        for b in (8, 4, 3, 2): rt[str(b)] = Q.serialize_check(get_proj(self.model, 0, "q_proj").weight.float(), b)
        write_json(self.R / "artifacts/pack_roundtrip.json", rt); self.memo = Q.AWQSearchMemo(); self._save_overheads()

    def _save_overheads(self): write_json(self.R / "artifacts/overheads.json", self.overheads)

    def restore(self):
        for blk in self.model.model.layers:
            if hasattr(blk.self_attn.o_proj, "lin"): blk.self_attn.o_proj = blk.self_attn.o_proj.lin
        with torch.no_grad():
            for n, p in self.model.named_parameters(): p.copy_(self.orig_state[n])

    # ------------------------------------------------------------------------------------------------------------- evaluation
    def quality(self, hs_mode):
        d, cfg = self.data, self.cfg; out = {}
        for key, w in (("wikitext2", d["wiki"]), ("c4_val", d["c4val"])):
            nll, cnt = E.eval_windows(self.model, w, self.dev, cfg.ppl_batch, self.pad_id); out[key] = dict(E.summarize_ppl(nll, cnt), window_nll=nll.tolist(), window_cnt=cnt.tolist())
        items = self.hs_items if hs_mode == "full" else self.hs_items[: cfg.hs_diag_n]; res = E.eval_hellaswag(self.model, items, self.dev, cfg.hs_batch, self.pad_id)
        out["hellaswag"] = dict(E.summarize_hs(res), subset=hs_mode, per_example=res)
        return out

    def dev_nll(self): return E.dev_nll(self.model, self.data["dev"], self.dev, self.cfg.ppl_batch, self.pad_id)

    # ------------------------------------------------------------------------------------------------------------- P3 / Q3 artifacts
    def score_stats(self):
        p = self.R / "artifacts/wanda_score_stats.json"
        if p.exists() and not self.cfg.force: return read_json(p)
        self.restore(); t = time.perf_counter(); s = P.wanda_score_statistics(self.model, self.stats, self.dev, self.cfg.p3_m_grid); sync(self.dev)
        self.overheads["wanda_score_statistics_s"] = time.perf_counter() - t; self._save_overheads(); write_json(p, s); return s

    def p3_alloc(self, s):
        p = self.R / f"artifacts/p3_alloc_{int(s*100)}.json"
        if p.exists() and not self.cfg.force: return read_json(p)
        ss = self.score_stats(); outs = [x[0] for x in self.shapes]; ins = [x[1] for x in self.shapes]; t = time.perf_counter()
        self.restore(); P.apply_pruning(self.model, self.stats, "wanda", self.dev, s=s); dev_uniform = self.dev_nll()
        best, log = P.tune_p3(self.model, self.stats, ss, self.shapes, s, self.cfg.p3_m_grid, self.cfg.p3_lambda_grid, self.dev_nll, self.restore, self.dev); self.restore()
        D = [r["D"][str(best["M"])] for r in ss]; alloc = P.p3_allocation(D, outs, ins, s, best["lam"])
        res = dict(s_target=s, M=best["M"], lam=best["lam"], dev_nll_selected=best["dev_nll"], dev_nll_uniform_wanda=dev_uniform, tuning_log=log, D=D, unit_names=[f"{l}.{n}" for l, n in self.units], alloc=alloc,
                   selection_rule="min development-set (32 x 512 C4-train) mean NLL over the (M, lambda) grid; no held-out data used", tuning_seconds=time.perf_counter() - t)
        self.overheads[f"p3_tuning_s_{int(s*100)}"] = res["tuning_seconds"]; self._save_overheads(); write_json(p, res); return res

    def q3_sensitivity(self):
        p = self.R / "artifacts/q3_sensitivity.json"
        if p.exists() and not self.cfg.force:
            out = {}
            for k, v in read_json(p).items(): l, n = k.split(".", 1); out[(int(l), n)] = {int(b): e for b, e in v.items()}
            return out
        self.restore(); t = time.perf_counter(); Es = Q.awq_sensitivity(self.model, self.stats, self.dev, C.Q3_BITS, self.memo); sync(self.dev)
        self.overheads["q3_sensitivity_s"] = time.perf_counter() - t; self._save_overheads()
        write_json(p, {f"{l}.{n}": {str(b): e for b, e in v.items()} for (l, n), v in Es.items()}); return Es

    def q3_alloc(self, target_bits):
        p = self.R / f"artifacts/q3_alloc_int{target_bits}.json"
        if p.exists() and not self.cfg.force: return read_json(p)
        Es = self.q3_sensitivity(); t = time.perf_counter()
        budget = storage_quant(self.model, self.rep, uniform_bit_map(self.model, target_bits), awq_o_scales=True)["packed_total_bytes"]
        outs = [x[0] for x in self.shapes]; ins = [x[1] for x in self.shapes]
        r = pu.greedy_bit_allocation([Es[u] for u in self.units], outs, ins, budget, q3_fixed_bytes(self.model, self.rep), C.Q3_BITS)
        res = dict(target_uniform_bits=target_bits, budget_bytes=budget, total_bytes=r["total_bytes"], bits=r["bits"], unit_names=[f"{l}.{n}" for l, n in self.units], trajectory=r["trajectory"], n_upgrades=len(r["trajectory"]), allocation_seconds=time.perf_counter() - t,
                   rule="greedy marginal calibration-output-error reduction per packed byte (integer knapsack heuristic), start all-2-bit, any higher allowed width considered")
        self.overheads[f"q3_alloc_s_{target_bits}"] = res["allocation_seconds"]; self._save_overheads(); write_json(p, res); return res

    # ------------------------------------------------------------------------------------------------------------- builders
    def build(self, family, param):
        m, st, dev = self.model, self.stats, self.dev; extra = {}
        if family == "baseline": return dict(per_unit={}), None
        if family in ("p1", "p2"): return dict(per_unit=P.apply_pruning(m, st, "mag" if family == "p1" else "wanda", dev, s=param)), None
        if family == "s24": return dict(per_unit=P.apply_pruning(m, st, "wanda", dev, structured24=True)), None
        if family == "p3":
            a = self.p3_alloc(param); self.restore(); info = P.apply_pruning(m, st, "wanda", dev, k_fn=P.p3_k_fn(a["alloc"], dev))
            outs = [x[0] for x in self.shapes]; ins = [x[1] for x in self.shapes]; Z = pu.uniform_zero_count(outs, ins, param); got = sum(v["zeros"] for v in info.values())
            assert got == Z, f"P3 zero count {got} != uniform budget {Z}"
            return dict(per_unit=info, p3=dict(M=a["M"], lam=a["lam"], target_zeros=Z, achieved_zeros=got, budget_match=True)), None
        if family == "q1":
            bm = uniform_bit_map(m, param); return dict(per_unit=Q.apply_q1(m, st, bm, dev)), bm
        if family == "q2":
            bm = uniform_bit_map(m, param)
            if param == 4 and "awq_equivalence" not in self.overheads:
                chk = Q.awq_equivalence_check(m, st, bm, dev, self.memo, self.data["calib"][0], self.restore); self.overheads["awq_equivalence"] = chk; self._save_overheads(); write_json(self.R / "artifacts/awq_equivalence_check.json", chk)
                print("AWQ full-precision rescale/fold check:", chk, flush=True); assert chk["logits_finite"]
            info = Q.build_awq(m, st, bm, dev, self.memo); return dict(per_unit=info), bm
        if family == "q3":
            a = self.q3_alloc(param); self.restore(); bm = {u: int(b) for u, b in zip(self.units, a["bits"])}
            info = Q.build_awq(m, st, bm, dev, self.memo); info["_q3"] = dict(budget_bytes=a["budget_bytes"], target_uniform_bits=param); return dict(per_unit=info), bm
        raise ValueError(family)

    # ------------------------------------------------------------------------------------------------------------- one condition
    def run_condition(self, name, family, param, hs_mode):
        cfg = self.cfg; path = self.R / "conditions" / f"{name}.json"
        if cfg.only and name not in cfg.only: return
        if path.exists() and not cfg.force: print(f"[skip] {name} (exists)", flush=True); return
        print(f"\n=== {name} ({family}, {param}) ===", flush=True); self.restore()
        if self.dev.startswith("cuda"): torch.cuda.empty_cache()
        sync(self.dev); t0 = time.perf_counter(); info, bm = self.build(family, param); sync(self.dev); comp_s = time.perf_counter() - t0
        per_unit = info.pop("per_unit"); extra = info
        errs = [v["rel_err"] for k, v in per_unit.items() if not k.startswith("_")]
        nnz_u, nnz = count_nnz(self.model); res = dict(name=name, family=family, param=param, hs_mode=hs_mode, compress_seconds=comp_s, calib_err_mean=float(np.mean(errs)) if errs else 0.0, calib_err_max=float(np.max(errs)) if errs else 0.0,
                                                       n_nonzero_eligible=nnz, n_eligible=self.rep["n_eligible"], eligible_nonzero_fraction=nnz / self.rep["n_eligible"], per_unit=per_unit, extra=extra, execution="dense FP16 matmul (fake-quantized / zero-masked weights; no sparse or low-bit kernels)")
        res["storage"] = dict(dense=storage_dense(self.rep))
        if family in ("p1", "p2", "p3", "s24"): res["storage"]["sparse16"] = storage_sparse(self.model, self.rep, nnz_u); res["representation"] = "unstructured 16-bit sparse (mask bit + FP16 nonzeros)"
        elif family in ("q1", "q2", "q3"):
            res["storage"]["packed"] = storage_quant(self.model, self.rep, bm, awq_o_scales=(family != "q1")); res["representation"] = "group-wise packed INT (G=128) + FP16 scale/zero-point" + ("" if family == "q1" else " + FP16 o_proj channel scales")
            res["bit_map"] = {f"{l}.{n}": b for (l, n), b in bm.items()}
            if family == "q3":
                q2 = storage_quant(self.model, self.rep, uniform_bit_map(self.model, param), awq_o_scales=True)["packed_total_bytes"]; got = res["storage"]["packed"]["packed_total_bytes"]
                res["budget_check"] = dict(q3_packed_bytes=got, q2_uniform_packed_bytes=q2, within_budget=got <= q2, slack_bytes=q2 - got); assert got <= q2
        else: res["representation"] = "dense FP16"
        if family in ("q2", "q3"): res["nonfinite_values"] = per_unit.get("_nonfinite_values", 0)
        res["quality"] = self.quality(hs_mode)
        q = res["quality"]; print(f"  wiki ppl {q['wikitext2']['ppl']:.3f} | c4 ppl {q['c4_val']['ppl']:.3f} | hs acc {q['hellaswag'].get('acc', float('nan')):.4f} acc_norm {q['hellaswag'].get('acc_norm', float('nan')):.4f} (n={q['hellaswag']['n']}) | compress {comp_s:.1f}s", flush=True)
        if not cfg.skip_timing:
            res["timing"] = benchmark(self.model, self.pool, self.dev, cfg.prefill_lens, cfg.decode_prompt, cfg.decode_new, cfg.timing_reps, cfg.timing_warmup)
            print(f"  prefill {cfg.prefill_lens[0]}: {res['timing'][f'prefill_{cfg.prefill_lens[0]}_ms_mean']:.1f} ms | decode/token {res['timing']['decode_ms_per_token_mean']:.2f} ms | peak {res['timing']['peak_allocated_mb']:.0f} MB", flush=True)
        write_json(path, res)

    def run_all(self):
        for name, fam, param, hs in C.CONDITIONS: self.run_condition(name, fam, param, hs)
        self.restore()

    # ------------------------------------------------------------------------------------------------------------- aggregation
    def finalize(self):
        cfg = self.cfg; conds = {}
        for name, fam, param, hs in C.CONDITIONS:
            p = self.R / "conditions" / f"{name}.json"
            if p.exists(): conds[name] = read_json(p)
        if "fp16" not in conds: print("baseline missing; skipping aggregation"); return
        base = conds["fp16"]; nd = cfg.hs_diag_n; boot = {}; B = C.BOOTSTRAP_RESAMPLES
        def hs_arrays(c, key, n=None):
            ex = sorted(c["quality"]["hellaswag"]["per_example"], key=lambda r: r["order"]); ex = ex[:n] if n else ex; return np.array([r[key] for r in ex])
        def pair(a, b, label):
            if a not in conds or b not in conds: return None
            A, Bc = conds[a], conds[b]; out = {}
            for k in ("wikitext2", "c4_val"): out[k] = pu.bootstrap_ppl(A["quality"][k]["window_nll"], Bc["quality"][k]["window_nll"], A["quality"][k]["window_cnt"], B, cfg.seed)
            n = min(A["quality"]["hellaswag"]["n"], Bc["quality"]["hellaswag"]["n"])
            for k, nm in (("correct", "hs_acc"), ("correct_norm", "hs_acc_norm")): out[nm] = pu.bootstrap_acc(hs_arrays(A, k, n), hs_arrays(Bc, k, n), B, cfg.seed)
            out["hs_n_common"] = n; out["definition"] = f"{a} minus {b}"; return out
        for a, b in (("p3_50", "p2_50"), ("p3_75", "p2_75"), ("q3_int4budget", "q2_int4"), ("q3_int3budget", "q2_int3")): r = pair(a, b, f"{a}-{b}"); boot[f"{a}__minus__{b}"] = r
        for name in conds:
            if name != "fp16": boot[f"{name}__minus__fp16"] = pair(name, "fp16", "")
        write_json(self.R / "bootstrap_results.json", boot)
        rows = []
        for name, c in conds.items():
            q = c["quality"]; hs = q["hellaswag"]; dn = min(nd, hs["n"]); a, an = hs_arrays(c, "correct", dn).mean(), hs_arrays(c, "correct_norm", dn).mean(); tm = c.get("timing", {}); st = c["storage"]
            tot = st.get("packed", st.get("sparse16", st["dense"])); tot_bytes = tot.get("packed_total_bytes", tot.get("sparse16_total_bytes", tot.get("dense_fp16_bytes")))
            bt = boot.get(f"{name}__minus__fp16") if name != "fp16" else None
            rows.append(dict(condition=name, family=c["family"], param=c["param"], eligible_nonzero_fraction=c["eligible_nonzero_fraction"], achieved_sparsity=1 - c["eligible_nonzero_fraction"],
                             wiki_ppl=q["wikitext2"]["ppl"], wiki_nll=q["wikitext2"]["mean_nll"], wiki_N=q["wikitext2"]["N"], c4_ppl=q["c4_val"]["ppl"], c4_nll=q["c4_val"]["mean_nll"], c4_N=q["c4_val"]["N"],
                             hs_n=hs["n"], hs_acc=hs["acc"], hs_acc_norm=hs["acc_norm"], hs_diag_n=dn, hs_diag_acc=float(a), hs_diag_acc_norm=float(an),
                             d_wiki_ppl=(bt["wikitext2"]["ppl_diff"]["point"] if bt else 0.0), d_wiki_ppl_lo=(bt["wikitext2"]["ppl_diff"]["ci"][0] if bt else 0.0), d_wiki_ppl_hi=(bt["wikitext2"]["ppl_diff"]["ci"][1] if bt else 0.0),
                             d_c4_ppl=(bt["c4_val"]["ppl_diff"]["point"] if bt else 0.0), d_c4_ppl_lo=(bt["c4_val"]["ppl_diff"]["ci"][0] if bt else 0.0), d_c4_ppl_hi=(bt["c4_val"]["ppl_diff"]["ci"][1] if bt else 0.0),
                             d_hs_acc_norm=(bt["hs_acc_norm"]["diff"]["point"] if bt else 0.0), d_hs_acc_norm_lo=(bt["hs_acc_norm"]["diff"]["ci"][0] if bt else 0.0), d_hs_acc_norm_hi=(bt["hs_acc_norm"]["diff"]["ci"][1] if bt else 0.0),
                             calib_err_mean=c["calib_err_mean"], calib_err_max=c["calib_err_max"], total_bytes=tot_bytes, total_mb=tot_bytes / 2 ** 20, dense_fp16_bytes=st["dense"]["dense_fp16_bytes"], representation=c["representation"], compress_seconds=c["compress_seconds"],
                             prefill_short_ms=tm.get(f"prefill_{cfg.prefill_lens[0]}_ms_mean", float("nan")), prefill_long_ms=tm.get(f"prefill_{cfg.prefill_lens[1]}_ms_mean", float("nan")), decode_ms_per_token=tm.get("decode_ms_per_token_mean", float("nan")), peak_mb=tm.get("peak_allocated_mb", float("nan"))))
        with open(self.R / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        write_json(self.R / "summary.json", rows); print(f"\nwrote {self.R/'summary.csv'} ({len(rows)} conditions) and bootstrap_results.json", flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description="EE-5102 / CS-6304 PA4 Task 1: model compression")
    ap.add_argument("--data_dir", default="../atml-pa4-datasets", help="course data repo (resolved relative to the repo root unless absolute)")
    ap.add_argument("--results_dir", default="results/task1")
    ap.add_argument("--model_id", default=C.MODEL_ID)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end run (writes to <results_dir>_smoke); NOT for reporting")
    ap.add_argument("--force", action="store_true", help="recompute conditions/artifacts even if they exist")
    ap.add_argument("--only", default="", help="comma-separated condition names to run, e.g. fp16,p2_50")
    ap.add_argument("--skip_timing", action="store_true")
    ap.add_argument("--ppl_batch", type=int, default=8)
    ap.add_argument("--hs_batch", type=int, default=4)
    return ap.parse_args()


def main():
    a = parse_args(); cfg = Task1Config(data_dir=a.data_dir, results_dir=a.results_dir, model_id=a.model_id, device=a.device, force=a.force, only=[x for x in a.only.split(",") if x], skip_timing=a.skip_timing, ppl_batch=a.ppl_batch, hs_batch=a.hs_batch)
    if a.smoke: cfg.apply_smoke()
    cfg.resolve(REPO_ROOT); print("results ->", cfg.results_path, "| data ->", cfg.data_path, flush=True)
    r = Runner(cfg); r.setup(); r.run_all(); r.finalize()
    print("\nTask 1 run complete.", flush=True)


if __name__ == "__main__":
    main()
