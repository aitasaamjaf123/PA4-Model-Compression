"""Builds task2_main.tex (mandatory Required-Evidence floats) and task2_appendix.tex (a few manual-requested extras) from the saved Task 2 results.
No plotting here; figures come from make_report_figures.py.

    python build_report_tex.py --results_dir path/to/task2 --out_dir task2_report

Only packages from the PA3 preamble are used (booktabs, graphicx, subcaption, adjustbox, array). Figure paths: task2_report/figures/<name>.pdf
Every number in the tables is read from the JSON files; nothing is typed by hand.
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np
import pandas as pd

FIG = "task2_report/figures/"
POLICIES = ("fp16", "sink_recent", "question_aware", "tokenwise_int4", "kivi_int4", "hybrid")
PL = {"fp16": "Full FP16", "sink_recent": "Sink+Recent", "question_aware": "Question-aware", "tokenwise_int4": "Token-wise INT4",
      "kivi_int4": "KIVI-style INT4", "hybrid": "Hybrid FP16+INT2"}


def load(p):
    with open(p) as f:
        return json.load(f)


def esc(s):
    return str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def isnan(x):
    return x is None or (isinstance(x, (float, np.floating)) and np.isnan(x))


def sci(x, d=1):
    if isnan(x):
        return "--"
    if x == 0:
        return "0"
    m, e = f"{x:.{d}e}".split("e")
    return f"${m}{{\\times}}10^{{{int(e)}}}$"


def sg(x, d=1):
    """signed number with typographic minus"""
    s = f"{x:+.{d}f}"
    return s.replace("-", "$-$")


def ci(d, scale=1.0, nd=1):
    return f"{sg(scale * d['diff'], nd)} [{sg(scale * d['lo'], nd)}, {sg(scale * d['hi'], nd)}]"


def pm(m, s, d=3):
    return f"{m:.{d}f}$\\pm${s:.{d}f}"


def mib(b):
    return b / 2 ** 20


def float_env(kind, body, caption, label, pos="!t"):
    return f"\\begin{{{kind}}}[{pos}]\n\\centering\n{body}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{{kind}}}\n"


def fig(name, caption, label, width="\\linewidth", pos="!t"):
    return float_env("figure", f"\\includegraphics[width={width}]{{{FIG}{name}.pdf}}", caption, label, pos)


def tab_head():
    return "\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{adjustbox}{max width=\\linewidth}\n"


def tab_foot():
    return "\\end{adjustbox}"


def table(label, caption, tabular, pos="!t"):
    return f"\\begin{{table}}[{pos}]\n\\centering\n{tab_head()}{tabular}\n{tab_foot()}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n"


def subtable(label, caption, tabular, width="\\linewidth"):
    return f"\\begin{{subtable}}{{{width}}}\n\\centering\n\\scriptsize\n\\setlength{{\\tabcolsep}}{{3pt}}\n\\begin{{adjustbox}}{{max width=\\linewidth}}\n{tabular}\n\\end{{adjustbox}}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{subtable}}\n"


def tabular(cols, header_lines, body_lines):
    return "\\begin{tabular}{@{}" + cols + "@{}}\n\\toprule\n" + "\n".join(header_lines) + "\n\\midrule\n" + "\n".join(body_lines) + "\n\\bottomrule\n\\end{tabular}"


# =============================================================================== Part A
def part_a(R):
    A = pd.DataFrame(load(R / "part_a" / "results.json"))
    be = load(R / "part_a" / "backend_support.json")
    Ls = sorted(A.L.unique())

    def cell(m, dt, L, kind):
        r = A[(A.method == m) & (A.dtype == dt) & (A.L == L)]
        if r.empty:
            return "--"
        r = r.iloc[0]
        if m == "dense" and dt == "fp32":
            return "ref."
        vals = [r.get("out_err_max")] if kind == "out" else [r.get(k) for k in ("dq_err_max", "dk_err_max", "dv_err_max")]
        vals = [v for v in vals if not isnan(v)]
        return sci(max(vals)) if vals else "--"

    head = ["& \\multicolumn{6}{c}{FP16} & \\multicolumn{6}{c}{FP32}\\\\", "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}",
            "& \\multicolumn{3}{c}{output} & \\multicolumn{3}{c}{gradient} & \\multicolumn{3}{c}{output} & \\multicolumn{3}{c}{gradient}\\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}",
            "$L$ & " + " & ".join(["Dense", "Tiled", "SDPA"] * 4) + "\\\\"]
    body = []
    for L in Ls:
        cells = []
        for dt in ("fp16", "fp32"):
            for kind in ("out", "grad"):
                cells += [cell(m, dt, L, kind) for m in ("dense", "tiled", "sdpa")]
        body.append(f"{int(L)} & " + " & ".join(cells) + "\\\\")
    ta = tabular("r" + "c" * 12, head, body)

    bk = {"FLASH_ATTENTION": "Flash attention", "EFFICIENT_ATTENTION": "Memory-efficient", "CUDNN_ATTENTION": "cuDNN attention", "MATH": "Math (reference)"}
    disp = sorted(set(A[A.sdpa_backend.notna()].sdpa_backend))
    brow = []
    for key, name in bk.items():
        cells = []
        for dt in ("fp16", "fp32"):
            for mode in ("forward", "forward_backward"):
                v = be[dt][key][mode]
                cells.append("yes" if v == "supported" else "no kernel")
        brow.append(f"{name} & " + " & ".join(cells) + " & " + ("\\textbf{dispatched}" if key in disp else "") + "\\\\")
    tb = tabular("lccccc", ["& \\multicolumn{2}{c}{FP16} & \\multicolumn{2}{c}{FP32} & \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", "Backend & fwd & fwd+bwd & fwd & fwd+bwd & default dispatch\\\\"], brow)

    oom = A[A.status.astype(str).str.startswith("OOM")]
    oom_txt = "; ".join(f"{r.method} {r.dtype.upper()} at $L{{=}}{int(r.L)}$ ({r.status.split('_')[-1]} pass)" for r in oom.itertuples()) or "none"
    d16 = A[(A.method == "dense") & (A.dtype == "fp16") & (A.L == 8192)].iloc[0]
    cap_a = ("Max.\\ absolute error of the forward output and of the backward gradients (max over $dQ,dK,dV$) against dense FP32 on the same dtype-rounded inputs "
             "($B{=}2,H{=}4,d_h{=}64$; ref.\\ = the reference itself; Tiled = 128$\\times$128 online-softmax tiles). "
             "-- : reference computed only for $L\\le4096$. Out-of-memory: " + oom_txt + f"; dense FP16 forward+backward at $L{{=}}8192$ peaks at {d16.fwdbwd_peak_alloc_MB / 1024:.1f}\\,GB.")
    cap_b = ("Forced-backend probe ($B{=}2,H{=}4,L{=}1024,d_h{=}64$, Tesla T4, sm75). Flash and cuDNN attention report no available kernel on this GPU; "
             "the default dispatch is the memory-efficient backend for every benchmarked condition.")
    body = "\\begin{subtable}{\\linewidth}\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{2.6pt}\n\\begin{adjustbox}{max width=\\linewidth}\n" + ta + \
        "\n\\end{adjustbox}\n\\caption{" + cap_a + "}\n\\label{tab:t2_attn_err}\n\\end{subtable}\n\n\\vspace{3pt}\n\n" + subtable("tab:t2_attn_backend", cap_b, tb)
    tex = "\\begin{table}[!t]\n\\centering\n" + body + "\\caption{\\textbf{Exact attention: numerical agreement, backends and unsupported operations.} Latency and memory are in Figure~\\ref{fig:t2_attn_cost}.}\n\\label{tab:t2_attn}\n\\end{table}\n"
    f = fig("fig_A1_latency_memory",
            "\\textbf{Exact attention cost vs.\\ sequence length} ($B{=}2,H{=}4,d_h{=}64$; Tesla T4; 10 warmed-up, CUDA-synchronized repetitions). Solid = FP16, dashed = FP32. "
            "(a,b) forward-only vs.\\ forward+backward latency; (c,d) peak allocated memory. The tiled online-softmax is a Python loop through autograd: its forward never forms the $L{\\times}L$ matrix "
            "(panel c) but its backward stores per-tile intermediates (panel d), and it is not a fused kernel. Dense FP32 forward+backward is out of memory at $L{=}8192$.",
            "fig:t2_attn_cost")
    return f + "\n" + tex


# =============================================================================== Part B
KIND = {"dense_mixed": "dense", "dense_near": "dense", "window_near": "window", "window_mixed": "window", "linear_mixed": "linear", "dilated_mixed": "dilated", "b3_mixed": "b3"}


def part_b(R):
    runs = [load(f) for f in sorted(glob.glob(str(R / "part_b" / "runs" / "*.json")))]
    g = {}
    for r in runs:
        g.setdefault((r["name"], r["K"]), []).append(r)
    theory = {r["kind"]: r for r in load(R / "part_b" / "theory_T256.json")["theory_T256"]}
    sw = pd.DataFrame(load(R / "part_b" / "inference_sweep.json"))
    Tmax = int(sw["T"].max())

    def ms(impl):
        r = sw[(sw["T"] == Tmax) & (sw.impl == impl) & (sw.status == "ok")]
        return float(r.ms_mean.iloc[0]) if len(r) else None

    time_of = {"dense": f"{ms('dense_sdpa_causal'):.1f}", "window": f"{ms('window64_dense_mask'):.1f} / {ms('window64_blocked_banded'):.1f}", "dilated": f"{ms('dilated_dense_mask'):.1f}",
               "linear": f"{ms('linear_elu1_chunked_state'):.1f}", "b3": f"{ms('b3_gated_local_recurrent'):.1f}"}
    spec = [("Dense (mixed)", "dense_mixed", (4, 8, 16), "test", True), ("Dense (near-only)", "dense_near", (16,), "test", True),
            ("Window-64 (near-only)", "window_near", (4, 8, 16), "test", True), ("Window-64 (mixed)", "window_mixed", (16,), "test", True),
            ("Dense (mixed) + $W{=}64$ mask, test only", "dense_mixed", (4, 8, 16), "test_window_mask_only", False),
            ("Dense (near-only) + $W{=}64$ mask, test only", "dense_near", (16,), "test_window_mask_only", False),
            ("Linear ELU+1 (mixed)", "linear_mixed", (4, 8, 16), "test", True), ("Local/dilated (mixed)", "dilated_mixed", (4, 16), "test", True),
            ("B3 gated local+state (mixed)", "b3_mixed", (16,), "test", True)]
    body = []
    for label, name, Ks, key, res in spec:
        for i, K in enumerate(Ks):
            rs = g[(name, K)]
            acc = []
            for reg in ("near", "far", "mixed"):
                a = np.array([r[key][f"K{K}_{reg}"]["acc"] for r in rs])
                acc.append(pm(a.mean(), a.std()))
            kind = KIND[name]
            th = theory[kind]
            extra = [f"{th['explicit_pairs_per_layer']:,}", f"{th['state_bytes_per_layer_fp32']:,}", time_of[kind]] if res else ["--", "--", "--"]
            body.append(f"{label if i == 0 else ''} & {K} & " + " & ".join(acc + extra) + "\\\\")
        body.append("\\addlinespace[1pt]")
    head = ["Model & $K$ & Near & Far & Mixed & Pairs/layer & State (B) & Time (ms)\\\\"]
    tb = tabular("lcccccrr", head, body)
    cap = ("\\textbf{MQAR test accuracy and resources.} Mean$\\pm$std over seeds 6304--6306 on 1,024 test sequences per (K, regime). Chance: 1/64\\,=\\,0.016 (label space); "
           "in-context 1/$K$\\,=\\,0.25/0.125/0.0625 for $K{=}4/8/16$. \\emph{Pairs/layer}: explicit attended query--key pairs at $T{=}256$ over all 4 heads (linear and B3 count only the intra-chunk pairs of the "
           "64-token chunked scan; earlier positions enter through the recurrent state). \\emph{State}: persistent FP32 bytes per layer (K/V cache for softmax variants; $(S,z)$ for linear; recurrent state + local K/V buffer for B3, "
           f"$\\le$ the linear comparator). \\emph{{Time}}: forward-only attention operator at $T{{=}}{Tmax}$ ($B{{=}}2,H{{=}}4,d_h{{=}}32$, fixed random inputs, ms); "
           "window is shown as masked-dense (materializes a $T{\\times}T$ boolean mask) / block-banded, and dilated is masked-dense; linear and B3 use a true chunked recurrent state. "
           "Every mixed-regime model at $K{=}16$ stays at the in-context chance level within the fixed 4,500-update budget.")
    out = table("tab:t2_mqar", cap, tb)
    f1 = fig("fig_B1_learning_curves",
             "\\textbf{MQAR learning curves.} Dev accuracy (mean$\\pm$std over 3 seeds, shaded) at the checkpoints 500--4,500 updates, each model scored on the regime it was trained on (mixed unless marked near-only). "
             "Dotted: label-space chance 1/64; dashed: in-context chance 1/$K$.", "fig:t2_mqar_curves")
    f2 = fig("fig_B2_distance_load_heatmap",
             "\\textbf{MQAR accuracy by source--query distance and associative load.} Mixed test set, each model evaluated at the $K$ it was trained at (row labels give the model and $K$). "
             "(a) all trained models; (b) isolation control: dense models with the $W{=}64$ mask imposed only at test time vs.\\ window models trained with it. "
             "A two-layer $W{=}64$ model has a 126-position receptive field, so distances $\\ge128$ are unreachable by construction.", "fig:t2_mqar_heat")
    return f1 + "\n" + f2 + "\n" + out


# =============================================================================== Part C
def part_c(R):
    S = load(R / "part_c" / "summary.json")
    P = S["policies"]
    comp = {(c["a"], c["b"]): c for c in S["comparisons"]}
    body = []
    for p in POLICIES:
        x = P[p]
        d = "--" if p == "fp16" else ci(comp[(p, "fp16")]["acc"], 100)
        ev = "--" if (x["evidence_retained"] is None) else f"{x['evidence_retained']:.3f}"
        km = "--" if x["k_mse"] is None else (f"{x['k_mse']:.3f}")
        vm = "--" if x["v_mse"] is None else (f"{x['v_mse']:.3f}")
        body.append(f"{PL[p]} & {100 * x['acc']:.1f} & {d} & {x['nll']:.3f} & {x['kl_post']:.3f} & {ev} & {x['n_fp16_positions']:.0f} & {mib(x['bytes']):.1f} & {100 * x['frac_fp16']:.1f} & {km} & {vm}\\\\")
    ta = tabular("lcccccrrrcc", ["Policy & Acc (\\%) & $\\Delta$Acc vs.\\ FP16 (pp) [95\\% CI] & NLL & KL & Evid.\\ kept & FP16 pos. & MiB & \\% FP16 & $K$ MSE & $V$ MSE\\\\"], body)
    cb = []
    for a, b in (("question_aware", "sink_recent"), ("kivi_int4", "tokenwise_int4"), ("hybrid", "question_aware"), ("hybrid", "kivi_int4"), ("hybrid", "tokenwise_int4")):
        c = comp[(a, b)]
        cb.append(f"{PL[a]} $-$ {PL[b]} & {ci(c['acc'], 100)} & {ci(c['nll'], 1, 3)}\\\\")
    tc = tabular("lcc", ["Contrast & $\\Delta$Acc (pp) [95\\% CI] & $\\Delta$NLL [95\\% CI]\\\\"], cb)
    nb = S["comparisons"][0]["acc"]["n_boot"]
    ref = S["fp16_reference_accuracy"]
    cap_a = (f"Matched case-specific INT4 channel-K/token-V byte budget; {S['n_prompts']} prompts, greedy decoding. The FP16 reference answers {int(round(ref * S['n_prompts']))}/{S['n_prompts']} correctly, "
             "so accuracy conditional on reference correctness equals the unconditional accuracy. NLL: reference-answer NLL (nats/answer); KL: post-prefill $D_{KL}(\\mathrm{FP16}\\|\\mathrm{policy})$ at the first answer position; "
             "Evid.\\ kept: fraction of gold-evidence tokens kept in FP16 (eviction and hybrid only); FP16 pos.: mean FP16 positions per prompt (quantized policies: the FP16 residual); "
             "MiB: mean realized serialized bytes incl.\\ scales, offsets, indices and FP16 residual; $K$/$V$ MSE: reconstruction error of the context cache.")
    cap_c = f"Paired bootstrap over prompts ({nb:,} resamples); pp = percentage points."
    inner = subtable("tab:t2_kv_main", cap_a, ta) + "\n\\vspace{3pt}\n\n" + subtable("tab:t2_kv_contrasts", cap_c, tc)
    t1 = "\\begin{table}[!t]\n\\centering\n" + inner + "\\caption{\\textbf{Matched-budget KV-cache fidelity.}}\n\\label{tab:t2_kv_fidelity}\n\\end{table}\n"
    f1 = fig("fig_C1_cell_breakdowns",
             "\\textbf{Retrieval accuracy and evidence retention by prompt factor.} Exact-match accuracy (top) and fraction of gold-evidence tokens kept in FP16 (bottom) by nominal context length, "
             "evidence location and number of distractor records (groups of 90/60/60 prompts; 10 prompts per full cell are descriptive only). Annotated 0 = zero accuracy. "
             "Retention is undefined for the quantization-only policies, which keep every position at reduced precision.", "fig:t2_kv_cells")
    # ---- qualitative
    Q = load(R / "part_c" / "qualitative_C_cases.json")
    qb = []
    for e in Q:
        cells = []
        for p in ("sink_recent", "question_aware", "tokenwise_int4", "kivi_int4", "hybrid"):
            x = e["policies"][p]
            out = x["output"].strip()
            txt = f"\\textbf{{{esc(out)}}}" if x["correct"] else (f"\\texttt{{{esc(out)}}}" if (out.isdigit() and len(out) <= 8) else "garbled")
            if x["evidence_retained"] is not None:
                txt += f" ({x['evidence_retained']:.2f})"
            cells.append(txt)
        qb.append(f"\\texttt{{{esc(e['id'])}}} & {e['L_ctx']} & {e['code']} & " + " & ".join(cells) + "\\\\")
    tq = tabular("llcccccc", ["Prompt & $L_{ctx}$ & Gold & Sink+Recent & Question-aware & Token-wise INT4 & KIVI INT4 & Hybrid\\\\"], qb)
    cap_q = ("\\textbf{Aligned greedy generations on four fixed prompts} (same prompts as Figure~\\ref{fig:t2_kv_masks}); bold = correct, parentheses = fraction of gold-evidence tokens kept in FP16. "
             "Full FP16 returns the gold code on all four. ``garbled'' = non-numeric text. Gold evidence spans and the evidence retention behind each answer are in the figure; the hybrid's wrong answer on the second prompt retains only part of the evidence in FP16.")
    f2 = fig("fig_C_qualitative_masks",
             "\\textbf{FP16 token-selection masks} for the four prompts of Table~\\ref{tab:t2_kv_qual} (dark = context position kept in FP16, 320 bins; red marker = gold evidence span, evaluation only and never given to a policy). "
             "Hybrid: all non-dark positions are stored in INT2.", "fig:t2_kv_masks")
    t2 = table("tab:t2_kv_qual", cap_q, tq)
    # ---- systems
    sb = []
    for p in POLICIES:
        x = P[p]
        sb.append(f"{PL[p]} & {x['score_ms']:.1f} & {x['compress_ms']:.1f} & {x['decompress_ms']:.1f} & {x['suffix_ms']:.1f} & {x['decode_ms']:.0f} & {mib(x['bytes']):.1f} & {mib(x['live_total_bytes']):.1f} & {mib(x['shared_decode_bytes']):.2f} & {x['peak_alloc_MB']:.0f}\\\\")
    pre = P["fp16"]["prefill_ms"]
    ts = tabular("lccccccccc", ["Policy & Scoring & Pack & Unpack & Question & Decode & Packed & Live total & Shared & Peak alloc.\\\\", "& (ms) & (ms) & (ms) & (ms) & (ms) & (MiB) & (MiB) & decode (MiB) & (MiB)\\\\"], sb)
    cap_s = (f"Per-prompt means over {S['n_prompts']} prompts (Tesla T4). The FP16 prefill ({pre:.0f}\\,ms mean) is identical for all policies and is not reduced by eviction or quantization, which happen after it; "
             "Question = question-suffix pass; Decode = greedy decoding of the answer (including EOS); Packed = serialized pre-question context cache; Live total = Packed + shared FP16 question/decode tokens; "
             "Shared decode = those FP16 tokens (larger for token-wise INT4 because its output is longer garbled text); Peak alloc.\\ = CUDA peak allocated during the policy run, i.e.\\ with dequantized FP16 tensors and the retained full prefill cache, so packed storage $\\ne$ allocated memory.")
    # ---- bench
    bench = load(R / "part_c" / "bench_pack.json")
    bd = {}
    for b in bench:
        bd.setdefault((b["B"], b["L"]), {})[b["layout"]] = b
    bb = []
    for (B, L), d in sorted(bd.items()):
        a = d["tokenwise_int4"]
        row = f"{B} & {L} & {mib(a['fp16_bytes']):.0f} & {mib(a['serialized_bytes']):.0f} & {mib(d['kivi_int2']['serialized_bytes']):.0f} & {a['decode_step_fp16_ms_mean']:.1f}"
        for k in ("tokenwise_int4", "kivi_int4", "kivi_int2"):
            r = d[k]
            row += f" & {r['pack_ms_mean']:.1f} & {r['unpack_ms_mean']:.1f} & {r['decode_step_unpack_plus_sdpa_ms_mean']:.1f}"
        bb.append(row + "\\\\")
    reps = bench[0]["reps"]
    tbn = tabular("cc" + "r" * 4 + "ccc" * 3, ["& & \\multicolumn{3}{c}{serialized (MiB)} & FP16 & \\multicolumn{3}{c}{Token-wise INT4 (ms)} & \\multicolumn{3}{c}{KIVI INT4 (ms)} & \\multicolumn{3}{c}{KIVI INT2 (ms)}\\\\",
                                        "\\cmidrule(lr){3-5}\\cmidrule(lr){7-9}\\cmidrule(lr){10-12}\\cmidrule(lr){13-15}",
                                        "$B$ & $L$ & FP16 & INT4 & INT2 & step & pack & unpack & step & pack & unpack & step & pack & unpack & step\\\\"], bb)
    cap_b = (f"Packed-cache micro-benchmark on random FP16 K/V for all 28 layers ($B\\in\\{{1,8\\}}$, $L\\in\\{{2048,4096\\}}$; mean of {reps} warmed-up, CUDA-synchronized repetitions). "
             "pack = bit-pack/quantize, unpack = dequantize to FP16, step = one decode step including unpacking the full cache before ordinary SDPA; FP16 step = the same step on the FP16 cache. "
             "Serialized INT4/INT2 bytes equal the budget formula $M_b(L)$ exactly (asserted).")
    inner = subtable("tab:t2_kv_sys_a", cap_s, ts) + "\n\\vspace{3pt}\n\n" + subtable("tab:t2_kv_bench", cap_b, tbn)
    t3 = "\\begin{table}[!t]\n\\centering\n" + inner + "\\caption{\\textbf{KV-cache systems cost.}}\n\\label{tab:t2_kv_systems}\n\\end{table}\n"
    return t1 + "\n" + f1 + "\n" + f2 + "\n" + t2 + "\n" + t3


# =============================================================================== appendix
def appendix(R):
    out = []
    # ---- A: correctness checks
    cz = load(R / "part_a" / "causality.json")
    ed = load(R / "part_a" / "edge_cases.json")
    rows = []
    for m, lab in (("dense", "Dense"), ("tiled", "Tiled (128)"), ("tiled_64", "Tiled (64)"), ("sdpa", "SDPA")):
        v = {x["dtype"]: x["max_change_at_positions_le_i"] for x in cz if x["method"] == m}
        er = ed["extreme_scores_fp32"]["results"][m]
        rows.append(f"{lab} & {sci(v['fp16'], 1) if v['fp16'] else '0'} & {sci(v['fp32'], 1) if v['fp32'] else '0'} & {sci(er['max_abs_err_vs_fp64'])} & {'no' if not (er['has_nan'] or er['has_inf']) else 'yes'}\\\\")
    ta = tabular("lcccc", ["Operator & future-perturbation, FP16 & future-perturbation, FP32 & extreme-score error vs.\\ FP64 & NaN/Inf\\\\"], rows)
    am = ed["all_masked_row_dense"]
    cap = (f"\\textbf{{Attention correctness checks.}} Max.\\ change of outputs at positions $\\le i$ after replacing keys/values at $j>i$ (causality, $L{{=}}512$, $i{{=}}256$; 0 = bit-identical); "
           f"error in FP32 on adversarial inputs (raw scores up to $|s|\\approx{ed['extreme_scores_fp32']['score_abs_max']:.0f}$, $\\sigma{{=}}7$ inputs) vs.\\ FP64 dense. "
           f"All-masked row (dense): output ${'= 0' if am['row5_abs_max'] == 0 else 'ne 0'}$, NaN: {'no' if not am['has_nan'] else 'yes'}, gradients finite: {'yes' if am['grads_finite'] else 'no'}; "
           f"SDPA on the same all-masked row: NaN {'no' if not ed['all_masked_row_sdpa'].get('has_nan', False) else 'yes'}.")
    out.append(table("tab:t2_app_checks", cap, ta))
    out.append(fig("fig_A_tile_size_ablation", "\\textbf{Tile-size ablation for the online-softmax attention} (128$\\times$128 vs.\\ 64$\\times$64 tiles). Both are exact (same errors); the smaller tiles are slower in this Python implementation. "
                   "Errors are shown for $L\\le4096$ where the FP32 reference is feasible.", "fig:t2_app_tiles"))
    # ---- B: B3 verification + sweep
    bc = load(R / "part_b" / "b3_budget_check.json")
    pred = load(R / "part_b" / "b3_prediction.json")
    brow = [f"Trainable parameters, dense baseline & {bc['dense_params']:,}\\\\", f"Trainable parameters, B3 & {bc['b3_params']:,} ({100 * (bc['param_ratio'] - 1):+.2f}\\%, within $\\pm5\\%$)\\\\",
            f"State per layer, linear ELU+1 comparator (FP32) & {bc['comparator_state_bytes_per_layer']:,} B\\\\",
            f"State per layer, B3 ($W_{{local}}{{=}}{bc['w_local']}$, $d_\\phi{{=}}{bc['d_phi']}$) & {bc['b3_state_bytes_per_layer']:,} B = {bc['b3_recurrent_bytes']:,} (recurrent $S,z$) + {bc['b3_local_buffer_bytes']:,} (local K/V buffer)\\\\",
            f"Rejected configuration $W_{{local}}{{=}}32$, $d_\\phi{{=}}24$ & {bc['requested_user_config_w32_dphi24_bytes']:,} B $>$ {bc['comparator_state_bytes_per_layer']:,} B (violates the byte match)\\\\"]
    tb = tabular("lp{0.6\\linewidth}", ["Quantity & Value\\\\"], brow)
    ptxt = (pred["prediction"].replace("<=", "$\\le$").replace(">>", "$\\gg$").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("32x32", "$32{\\times}32$"))
    stxt = esc(pred["selection_rule"]).replace("(W\\_local, d\\_phi)", "($W_{local}$, $d_\\phi$)")
    cap = ("\\textbf{B3 parameter and state-byte verification} (asserted in code). B3: all four heads attend an exact $W_{local}$-token window and read a decaying linear-attention state ($\\phi=\\mathrm{ELU}{+}1$, input-dependent retention gate $\\beta_t$, per-head output gate). "
           f"\\emph{{Pre-registered prediction}} (written {esc(pred['written_at'])}, before any B3 training): {ptxt} \\emph{{Development-selection rule}}: {stxt}")
    out.append(table("tab:t2_app_b3", cap, tb))
    out.append(fig("fig_B_inference_scaling_sweep", "\\textbf{Forward-only inference sweep} of the five attention mechanisms ($T\\in\\{256,1024,4096,8192\\}$, $B{=}2$, $H{=}4$, $d_h{=}32$, fixed random inputs). "
                   "Dashed variants materialize dense boolean masks (quadratic work and memory); block-banded and the chunked linear/B3 scans do not materialize a $T{\\times}T$ tensor. "
                   "Fewer attended pairs did not translate into lower latency for the masked implementations.", "fig:t2_app_sweep"))
    # ---- C: C1 validation, per-cell accuracy, hybrid allocation
    v = pd.DataFrame(load(R / "part_c" / "c1_validation.json"))
    rows = [f"Prompts validated & {len(v)} (stratified over context length, evidence location, distractors)\\\\",
            f"$\\max|\\Delta\\text{{logit}}|$, full forward vs.\\ split prefill/decode & {v.max_abs_full_vs_split.max():.4f} (FP16 resolution at $|$logit$|\\in[16,32)$ is 0.0156)\\\\",
            f"$\\max|\\Delta\\text{{logit}}|$, full forward vs.\\ 100\\% cache through the editing path & {v.max_abs_full_vs_edit100.max():.4f}\\\\",
            f"Pass at $\\mathrm{{atol}}{{=}}10^{{-2}}$ (rtol $10^{{-2}}$) & {int(v.allclose_atol1e2_rtol1e2.sum())}/{len(v)}\\\\",
            f"$D_{{KL}}$(full $\\|$ 100\\%-cache path), max & {sci(v.kl_full_vs_edit100.max(), 1)}\\\\",
            f"Top-1 token identical (full / split / edited) & {int(v.top1_equal.sum())}/{len(v)}\\\\", f"All logits finite & {int(v.all_finite.sum())}/{len(v)}\\\\",
            f"Greedy generation identical to HF \\texttt{{generate}} & {int(v.generation_matches_hf_generate.sum())}/{len(v)}\\\\",
            "Eviction: physical cache length $=$ kept $+$ suffix, next absolute RoPE position $=$ total length & asserted on all validated prompts\\\\"]
    tv = tabular("lp{0.55\\linewidth}", ["Check & Result\\\\"], rows)
    S = load(R / "part_c" / "summary.json")
    cells = S["c1_fp16_cell_accuracy"]
    gb = []
    for ct in (2048, 4096):
        for ps in ("start", "middle", "end"):
            gb.append(f"{ct} & {ps} & " + " & ".join(f"{int(round(cells[f'ctx{ct}_{ps}_d{d}']['acc'] * cells[f'ctx{ct}_{ps}_d{d}']['n']))}/{cells[f'ctx{ct}_{ps}_d{d}']['n']}" for d in (0, 2, 8)) + "\\\\")
    tg = tabular("llccc", ["Context & Evidence & 0 distr. & 2 distr. & 8 distr.\\\\"], gb)
    la = S["length_audit"]
    cap = (f"\\textbf{{Full-precision cache reference (C1).}} (a) Equivalence of the cache-editing path with an ordinary forward pass on Qwen2.5-1.5B-Instruct (FP16, SDPA). "
           f"(b) Full-cache retrieval on every prompt cell (correct/10). Actual encoded prompt lengths (chat template applied): context {min(r['L_ctx'] for r in [json.loads(l) for l in open(R / 'part_c' / 'per_prompt.jsonl')])}--"
           f"{max(r['L_ctx'] for r in [json.loads(l) for l in open(R / 'part_c' / 'per_prompt.jsonl')])} tokens, total {la['total_len_min']}--{la['total_len_max']} (nominal 2,048/4,096).")
    out.append("\\begin{table}[!t]\n\\centering\n" + subtable("tab:t2_app_c1a", "Equivalence checks.", tv) + "\n\\vspace{3pt}\n\n" + subtable("tab:t2_app_c1b", "Full-FP16 accuracy per prompt cell.", tg) +
               f"\\caption{{{cap}}}\n\\label{{tab:t2_app_c1}}\n\\end{{table}}\n")
    rows = [json.loads(l) for l in open(R / "part_c" / "per_prompt.jsonl")]
    hb = []
    for ct in (2048, 4096):
        rs = [r for r in rows if r["ctx_target"] == ct]
        h = [r["policies"]["hybrid"]["info"] for r in rs]
        qa = [r["policies"]["question_aware"]["info"]["n_fp16_positions"] for r in rs]
        fr = [r["policies"]["hybrid"]["frac_fp16"] for r in rs]
        hb.append(f"{ct} & {len(rs)} & {np.mean([r['L_ctx'] for r in rs]):.0f} & {mib(np.mean([r['budget_bytes'] for r in rs])):.1f} & {np.mean(qa):.0f} & {np.mean([i['n_fp16_positions'] for i in h]):.0f} "
                  f"& {np.mean([i['K_high'] for i in h]):.0f} & {np.mean([i['n_int2_positions'] for i in h]):.0f} & {np.mean([i['index_bytes'] for i in h]):.0f} & {100 * np.mean(fr):.1f} "
                  f"& {np.mean([r['policies']['hybrid']['score_ms'] for r in rs]):.1f} & {np.mean([r['policies']['hybrid']['compress_ms'] for r in rs]):.1f} & {np.mean([r['policies']['hybrid']['decompress_ms'] for r in rs]):.1f}\\\\")
    th = tabular("cccccccccccc" + "c", ["Context & $n$ & $L_{ctx}$ & Budget & \\multicolumn{1}{c}{Evict.} & \\multicolumn{3}{c}{Hybrid positions} & Index & \\% FP16 & \\multicolumn{3}{c}{Hybrid cost (ms)}\\\\",
                                        "\\cmidrule(lr){6-8}\\cmidrule(lr){11-13}", "& & (mean) & (MiB) & FP16 pos. & FP16 & of which top-$K$ & INT2 & (B) & bytes & score & pack & unpack\\\\"], hb)
    out.append(table("tab:t2_app_hybrid", "\\textbf{Hybrid precision allocation (C4).} Largest $K_{high}$ such that FP16 positions (8 sink + 64 recent + $K_{high}$), INT2 groups with metadata, int32 indices and FP16 residual fit the INT4 reference budget; "
                     "the INT2 region forms complete 64-token groups here (no FP16 residual). Selection costs are the question-aware scoring pass and the pack/unpack (reordering) time. "
                     "Realized bytes never exceeded the reference budget (asserted for every prompt).", th))
    return "\n".join(out)


HEAD = ("% Auto-generated by task2_report/scripts/build_report_tex.py -- do not edit by hand; re-run the script instead.\n"
        "% Requires only packages already in the PA3 preamble: graphicx, booktabs, subcaption, adjustbox, array.\n"
        "% Figures are expected at task2_report/figures/*.pdf (made by make_report_figures.py).\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--out_dir", default="task2_report")
    a = ap.parse_args()
    R, O = Path(a.results_dir), Path(a.out_dir)
    O.mkdir(parents=True, exist_ok=True)
    main = HEAD + "\n% ===== Part A: exact attention =====\n" + part_a(R) + "\n% ===== Part B: MQAR =====\n" + part_b(R) + "\n% ===== Part C: KV cache =====\n" + part_c(R)
    (O / "task2_main.tex").write_text(main)
    (O / "task2_appendix.tex").write_text(HEAD + "\n" + appendix(R))
    print("wrote", O / "task2_main.tex", "and", O / "task2_appendix.tex")
