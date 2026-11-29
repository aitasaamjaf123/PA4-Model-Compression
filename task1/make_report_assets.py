"""Builds the LaTeX-ready Task 1 report assets (NeurIPS 5.5in text width) from results/task1 -- no GPU / torch needed.

    python task1/make_report_assets.py --results_dir results/task1 --out latex_report/results/task1

Writes tab_t1_*.tex (full table environments; pure re-formatting of the saved results, no new numbers) into --out. Add --with_figures to also re-render
fig_t1_*.pdf/png at column width (not run by default).
MAIN-TEXT assets = assignment 'Required Evidence'. APPENDIX assets (names end in _app) = things the manual asks for outside Required Evidence.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PSH = [p.replace("_proj", "") for p in PROJ]
LAB = {"fp16": "FP16", "p1_25": "P1 mag. 25\\%", "p1_50": "P1 mag. 50\\%", "p1_75": "P1 mag. 75\\%", "p2_25": "P2 Wanda 25\\%", "p2_50": "P2 Wanda 50\\%", "p2_75": "P2 Wanda 75\\%",
       "p3_50": "P3 OWL-Wanda 50\\%", "p3_75": "P3 OWL-Wanda 75\\%", "s24_50": "2:4 Wanda 50\\%", "q1_int8": "Q1 INT8", "q1_int4": "Q1 INT4", "q1_int3": "Q1 INT3", "q2_int8": "Q2 INT8",
       "q2_int4": "Q2 INT4", "q2_int3": "Q2 INT3", "q3_int4budget": "Q3 INT4-budget", "q3_int3budget": "Q3 INT3-budget"}
SHORT = {"fp16": "FP16", "p1_50": "P1-50", "p2_50": "P2-50", "p3_50": "P3-50", "q1_int4": "Q1-4", "q2_int4": "Q2-4", "q3_int4budget": "Q3-4", "q1_int3": "Q1-3", "q2_int3": "Q2-3", "q3_int3budget": "Q3-3"}
COL = dict(p1="#7f7f7f", p2="#0072B2", p3="#D55E00", s24="#009E73", q1="#7f7f7f", q2="#0072B2", q3="#D55E00")
NAME = dict(p1="P1 magnitude", p2="P2 Wanda", p3="P3 OWL-Wanda", s24="2:4 Wanda", q1="Q1 RTN", q2="Q2 AWQ-style", q3="Q3 mixed AWQ")
plt.rcParams.update({"font.size": 6.5, "axes.labelsize": 6.5, "axes.titlesize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                     "grid.alpha": 0.25, "grid.linewidth": 0.4, "pdf.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150})


def rj(p):
    with open(p) as f: return json.load(f)


# ------------------------------------------------------------------------------------------------------ formatting
def sci(x, d=1):
    m, e = f"{abs(x):.{d}e}".split("e"); return f"{m}{{\\times}}10^{{{int(e)}}}"


def ppl(x): return f"${sci(x)}$" if x >= 1e4 else (f"{x:.1f}" if x >= 100 else f"{x:.2f}")


def dppl(x):
    s = "$+$" if x >= 0 else "$-$"; a = abs(x)
    return f"${'+' if x >= 0 else '-'}{sci(a)}$" if a >= 1e4 else s + (f"{a:.1f}" if a >= 100 else f"{a:.2f}")


def pp(x, d=2): return ("$+$" if x >= 0 else "$-$") + f"{abs(x) * 100:.{d}f}"


def dk(x):
    a = abs(x); return f"${'+' if x >= 0 else '-'}{a / 1e3:.1f}$k" if a >= 1e4 else dppl(x)


def stack(pt, lo, hi, f): return f"\\shortstack{{{f(pt)}\\\\ {{[}}{f(lo)}, {f(hi)}{{]}}}}"


def ci_ppl(pt, lo, hi): return stack(pt, lo, hi, dk)


def ci_pp(pt, lo, hi): return stack(pt, lo, hi, pp)


def pct(x, d=1): return f"{x * 100:.{d}f}"


def savefig(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig)


def write_tex(out, name, body): (out / f"{name}.tex").write_text(body.strip() + "\n")


def grid(vals, nL): return np.array(vals, dtype=float).reshape(nL, 7).T


def heat(ax, M, title, cmap, label, norm=None, ticks=None, ticklabels=None, fig=None):
    im = ax.imshow(M, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest"); ax.grid(False)
    ax.set_yticks(range(7)); ax.set_yticklabels(PSH); ax.set_xticks([0, 9, 18, 27]); ax.set_xlabel("layer", labelpad=1); ax.set_title(title, pad=2, loc="left")
    ax.tick_params(length=1.5, pad=1); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.05, aspect=14); cb.set_label(label, labelpad=1); cb.ax.tick_params(length=1.5, pad=1); cb.outline.set_linewidth(0.3)
    if ticks is not None: cb.set_ticks(ticks); cb.set_ticklabels(ticklabels)
    return im


# ------------------------------------------------------------------------------------------------------ figures
def fig_maps(R, out, nL):
    art = R / "artifacts"; p50, p75 = rj(art / "p3_alloc_50.json"), rj(art / "p3_alloc_75.json"); Es = rj(art / "q3_sensitivity.json")
    q4, q3 = rj(art / "q3_alloc_int4.json"), rj(art / "q3_alloc_int3.json")
    fig, axs = plt.subplots(2, 3, figsize=(5.5, 2.75), constrained_layout=True)
    heat(axs[0, 0], grid(p50["D"], nL) * 100, f"(a) P3 sensitivity: outlier ratio $D$ ($M$={p50['M']})", "magma", "% scores $>M\\cdot$mean", fig=fig)
    heat(axs[0, 1], grid(p50["alloc"]["s_eff"], nL) * 100, f"(b) P3 sparsity, 50% target ($\\lambda$={p50['lam']})", "viridis", "% zeroed", fig=fig)
    heat(axs[0, 2], grid(p75["alloc"]["s_eff"], nL) * 100, f"(c) P3 sparsity, 75% target ($\\lambda$={p75['lam']}, $M$={p75['M']})", "viridis", "% zeroed", fig=fig)
    units = [f"{l}.{n}" for l in range(nL) for n in PROJ]; sens = [np.log10(max(Es[u]["2"], 1e-30)) for u in units]
    heat(axs[1, 0], grid(sens, nL), "(d) Q3 sensitivity: $\\log_{10}$ error, 2-bit", "magma", "$\\log_{10}\\|WX-\\hat WX\\|_F^2$", fig=fig)
    cm = ListedColormap(["#b2182b", "#ef8a62", "#67a9cf", "#2166ac"]); nm = BoundaryNorm([1.5, 2.5, 3.5, 5.5, 8.5], cm.N)
    for ax, v, t in ((axs[1, 1], q4, "(e) Q3 bits, INT4 budget"), (axs[1, 2], q3, "(f) Q3 bits, INT3 budget")):
        heat(ax, grid(v["bits"], nL), t, cm, "bits", norm=nm, ticks=[2, 3, 4.5, 7], ticklabels=["2", "3", "4", "8"], fig=fig)
    savefig(fig, out, "fig_t1_maps")


def fig_calib(S, out):
    fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.85), constrained_layout=True)
    for ax, (col, lab, logy) in zip(axs, (("wiki_ppl", "WikiText-2 PPL", True), ("c4_ppl", "C4-val PPL", True), ("hs_diag_acc_norm", "HellaSwag acc\\_norm (512)", False))):
        for fam in ("p1", "p2", "p3", "s24", "q1", "q2", "q3"):
            d = S[S.family == fam]
            if len(d): ax.scatter(d.calib_err_mean, d[col], c=COL[fam], marker="o" if fam in ("p1", "p2", "p3", "s24") else "s", s=14, lw=0.3, edgecolors="white", label=NAME[fam], zorder=3)
        ax.set_xscale("log"); ax.set_xlabel("mean rel. layer-output error (calib.)", labelpad=1); ax.set_ylabel(lab.replace("\\_", "_"), labelpad=1); ax.grid(True)
        if logy: ax.set_yscale("log")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=7, frameon=False, handletextpad=0.2, columnspacing=0.9)
    savefig(fig, out, "fig_t1_calib_vs_heldout")


def fig_curves(S, out):
    base = S[S.condition == "fp16"].iloc[0]; fig, axs = plt.subplots(2, 2, figsize=(5.5, 3.1), constrained_layout=True)
    for j, (col, lab, logy) in enumerate((("wiki_ppl", "WikiText-2 PPL", True), ("hs_diag_acc_norm", "HellaSwag acc_norm (first 512)", False))):
        ax = axs[0, j]
        for fam, mk in (("p1", "o"), ("p2", "o"), ("p3", "o"), ("s24", "*")):
            d = S[S.family == fam].sort_values("param")
            if len(d): ax.plot(d.param * 100, d[col], marker=mk, ls="-" if fam != "s24" else "", c=COL[fam], ms=3 if fam != "s24" else 7, lw=1, label=NAME[fam])
        ax.axhline(base[col], c="k", ls="--", lw=0.6, label="FP16"); ax.set_xlabel("eligible-weight sparsity (%)", labelpad=1); ax.set_ylabel(lab); ax.set_xticks([25, 50, 75]); ax.grid(True)
        if logy: ax.set_yscale("log")
        ax = axs[1, j]
        for fam, mk in (("q1", "s"), ("q2", "s"), ("q3", "D")):
            d = S[S.family == fam].sort_values("total_mb")
            if len(d): ax.plot(d.total_mb, d[col], marker=mk, ls="-" if fam != "q3" else "", c=COL[fam], ms=3, lw=1, label=NAME[fam])
        ax.scatter([base.total_mb], [base[col]], c="k", marker="X", s=18, label="FP16", zorder=4); ax.set_xlabel("packed model size (MiB, incl. metadata)", labelpad=1); ax.set_ylabel(lab); ax.grid(True)
        if logy: ax.set_yscale("log")
    axs[1, 0].set_yticks([16, 20, 30, 50, 100]); axs[1, 0].set_yticklabels(["16", "20", "30", "50", "100"]); axs[1, 0].minorticks_off(); axs[1, 0].set_ylim(14, 125)
    axs[0, 0].legend(frameon=False, handlelength=1.4, loc="upper left"); axs[1, 0].legend(frameon=False, handlelength=1.4, loc="center right", bbox_to_anchor=(1.0, 0.62))
    savefig(fig, out, "fig_t1_quality_curves_app")


# ------------------------------------------------------------------------------------------------------ tables
def tab_main(S, out):
    order = list(LAB); S = S.set_index("condition"); fp = S.loc["fp16"]; rows = []; prev = None
    for c in order:
        r = S.loc[c]; fam = r.family
        if prev is not None and fam != prev and not (prev in ("p1", "p2", "p3", "s24") and fam in ("p1", "p2", "p3", "s24") and False): rows.append("\\midrule")
        prev = fam
        dW = "---" if c == "fp16" else dppl(r.d_wiki_ppl); dC = "---" if c == "fp16" else dppl(r.d_c4_ppl); dH = "---" if c == "fp16" else pp(r.d_hs_acc_norm)
        rows.append(f"{LAB[c]} & {r.total_mb:,.0f} & {ppl(r.wiki_ppl)} & {dW} & {ppl(r.c4_ppl)} & {dC} & {int(r.hs_n)} & {pct(r.hs_acc)} & {pct(r.hs_acc_norm)} & {dH} \\\\".replace(",", "\\,"))
    body = "\n".join(rows)
    cap = ("\\textbf{Task~1 quality and storage of all compression conditions} (\\texttt{Qwen2.5-1.5B}, zero-shot; $N{=}50{,}000$ scored tokens per perplexity suite). Size: stored MiB under the sparse-16 format (P*, 2:4) or packed format incl.\\ scales/zero-points (Q*); "
           "FP16 is dense. $\\Delta$ = paired change from FP16 (PPL: absolute; HellaSwag: acc\\_norm in pp on the common subset). Conditions with $n{=}512$ use the diagnostic subset; FP16 on those 512 examples has acc\\_norm "
           f"{pct(fp.hs_diag_acc_norm)}\\%. All results are dense FP16 execution of zero-masked / fake-quantized weights.")
    write_tex(out, "tab_t1_main", f"""\\begin{{table}}[!t]
\\centering
\\caption{{{cap}}}
\\label{{tab:t1-main}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{adjustbox}}{{max width=\\linewidth}}
\\begin{{tabular}}{{lrrrrrrrrr}}
\\toprule
 & \\textbf{{Size}} & \\textbf{{Wiki}} & \\textbf{{$\\Delta$Wiki}} & \\textbf{{C4}} & \\textbf{{$\\Delta$C4}} & \\textbf{{HS}} & \\textbf{{HS}} & \\textbf{{HS}} & \\textbf{{$\\Delta$HS}} \\\\
\\textbf{{Condition}} & \\textbf{{(MiB)}} & \\textbf{{PPL}} & \\textbf{{PPL}} & \\textbf{{PPL}} & \\textbf{{PPL}} & $n$ & \\textbf{{acc}} & \\textbf{{acc\\_n}} & \\textbf{{acc\\_n}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{adjustbox}}
\\end{{table}}""")


def tab_paired(boot, M2, out):
    def row(key, lab, budget):
        r = boot[key]; w, c = r["wikitext2"]["ppl_diff"], r["c4_val"]["ppl_diff"]; a, an = r["hs_acc"]["diff"], r["hs_acc_norm"]["diff"]
        return f"{lab} ({r['hs_n_common']}) & {budget} & {ci_ppl(w['point'], *w['ci'])} & {ci_ppl(c['point'], *c['ci'])} & {ci_pp(a['point'], *a['ci'])} & {ci_pp(an['point'], *an['ci'])} \\\\[2pt]"
    m2 = {(r["comparison"]): r for r in M2.to_dict("records")}
    def bud(prefix, unit):
        r = [v for k, v in m2.items() if k.startswith(prefix)][0]; assert int(r['target']) == int(r['achieved']) or unit == "bytes"; return f"\\num{{{int(r['achieved'])}}}~{unit}"
    rows = [row("p3_50__minus__p2_50", "P3$-$P2, 50\\%", bud("P3 vs P2/P1 @ 50", "zeros")), row("p3_75__minus__p2_75", "P3$-$P2, 75\\%", bud("P3 vs P2/P1 @ 75", "zeros")),
            row("q3_int4budget__minus__q2_int4", "Q3$-$Q2, INT4", bud("Q3 vs Q2 INT4", "bytes")), row("q3_int3budget__minus__q2_int3", "Q3$-$Q2, INT3", bud("Q3 vs Q2 INT3", "bytes"))]
    write_tex(out, "tab_t1_paired", f"""\\begin{{table}}[!t]
\\centering
\\caption{{\\textbf{{Matched-budget checks and paired differences}} (first minus second method; 95\\% percentile bootstrap, 2{{,}}000 resamples; PPL: whole evaluation windows resampled, pooled NLL recomputed before exponentiating; HellaSwag: examples resampled, differences in pp). Budget: target (Q2/P2) = achieved (P3/Q3) for zeroed eligible weights (P3) or total packed bytes incl.\\ metadata, $o$-proj scales and FP16 excluded parameters (Q3). Each cell: point estimate with 95\\% CI below; k = thousands. Negative PPL / positive accuracy favours the first method; ($n$) = HellaSwag examples (2{{,}}000 for 50\\%/Q3, 512 for P3 at 75\\%).}}
\\label{{tab:t1-paired}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{adjustbox}}{{max width=\\linewidth}}
\\begin{{tabular}}{{llcccc}}
\\toprule
\\textbf{{Pair ($n$ HS)}} & \\textbf{{Matched budget (target = achieved)}} & \\textbf{{$\\Delta$Wiki PPL}} & \\textbf{{$\\Delta$C4 PPL}} & \\textbf{{$\\Delta$HS acc (pp)}} & \\textbf{{$\\Delta$HS acc\\_n (pp)}} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{adjustbox}}
\\end{{table}}""")


def tab_transfer(R, S, out):
    art = R / "artifacts"; Sx = S.set_index("condition"); rows = []
    for s in (50, 75):
        v = rj(art / f"p3_alloc_{s}.json")
        for c, dev in ((f"p2_{s}", v["dev_nll_uniform_wanda"]), (f"p3_{s}", v["dev_nll_selected"])):
            from_c = rj(R / "conditions" / f"{c}.json")["quality"]; rows.append(f"{s}\\% & {LAB[c].split(' 5')[0].split(' 7')[0]} & {dev:.3f} & {from_c['wikitext2']['mean_nll']:.3f} & {from_c['c4_val']['mean_nll']:.3f} & {Sx.loc[c].calib_err_mean:.4f} \\\\")
    sp = pd.read_csv(R / "tables/mandatory/M6_calibration_error_vs_heldout_spearman.csv"); srows = []
    for r in sp.itertuples():
        nm = r.held_out_metric.replace("HellaSwag acc_norm (first 512)", "HellaSwag acc\\_n (512)"); sg = lambda v: (f"{v:+.2f}").replace("-", "$-$"); srows.append(f"{nm} & {sg(r.spearman_all)} & {sg(r.spearman_pruning)} & {sg(r.spearman_quant)} \\\\")
    write_tex(out, "tab_t1_transfer", f"""\\begin{{table}}[!t]
\\centering
\\caption{{\\textbf{{Does the calibration/development criterion carry over?}} Left: P3 hyper-parameters were chosen on development NLL only (32 C4-train sequences); NLL on the two held-out suites and mean calibration layer-output error are shown for P2 (uniform) and P3. Right: Spearman rank correlation between mean calibration layer-output error and held-out metric across all non-baseline conditions (17 for ``all'', 9/8 for the pruning/quantization subsets; negative HellaSwag correlation = lower error, higher accuracy).}}
\\label{{tab:t1-transfer}}
\\scriptsize
\\begin{{minipage}}[c]{{0.55\\linewidth}}
\\centering
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{llcccc}}
\\toprule
\\textbf{{Sp.}} & \\textbf{{Method}} & \\textbf{{Dev}} & \\textbf{{Wiki}} & \\textbf{{C4}} & \\textbf{{Calib.}} \\\\
 & & \\textbf{{NLL}} & \\textbf{{NLL}} & \\textbf{{NLL}} & \\textbf{{err.}} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{minipage}}\\hfill
\\begin{{minipage}}[c]{{0.43\\linewidth}}
\\centering
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{lccc}}
\\toprule
\\textbf{{Held-out}} & \\textbf{{All}} & \\textbf{{Prune}} & \\textbf{{Quant}} \\\\
\\midrule
{chr(10).join(srows)}
\\bottomrule
\\end{{tabular}}
\\end{{minipage}}
\\end{{table}}""")


def tab_resources(R, S, out):
    ov = rj(R / "artifacts/overheads.json"); Sx = S.set_index("condition"); fp = Sx.loc["fp16"]; sel = ["fp16", "p2_50", "p3_50", "s24_50", "p2_75", "q1_int4", "q2_int4", "q3_int4budget", "q2_int3", "q3_int3budget"]; rows = []
    for c in sel:
        r = Sx.loc[c]; rep = {"p": "sparse-16", "s": "sparse-16", "q": "packed INT", "b": "dense FP16"}[r.family[0] if r.family != "baseline" else "b"]
        rows.append(f"{LAB[c]} & {rep} & {r.total_mb:,.0f} & {r.total_bytes / r.dense_fp16_bytes:.3f} & {r.compress_seconds:.1f} & {r.peak_mb:,.0f} & {r.prefill_short_ms:.0f} & {r.prefill_long_ms:.0f} & {r.decode_ms_per_token:.1f} & {r.decode_ms_per_token / fp.decode_ms_per_token:.2f} \\\\".replace(",", "\\,"))
        if c in ("fp16", "s24_50", "q3_int4budget"): rows.append("\\midrule")
    rows = rows[:-1] if rows[-1] == "\\midrule" else rows
    cost = (f"calibration activation capture {ov['calibration_capture_s']:.1f}\\,s; Wanda score statistics {ov['wanda_score_statistics_s']:.1f}\\,s; P3 tuning (12 dev-set grid points, dev-set perplexity evaluations) {ov['p3_tuning_s_50']:.0f}\\,s / {ov['p3_tuning_s_75']:.0f}\\,s (50\\% / 75\\%); "
            f"Q3 sensitivity table {ov['q3_sensitivity_s']:.1f}\\,s and greedy allocation {ov['q3_alloc_s_4']:.2f}\\,s / {ov['q3_alloc_s_3']:.2f}\\,s (INT4 / INT3)")
    write_tex(out, "tab_t1_resources", f"""\\begin{{table}}[!t]
\\centering
\\caption{{\\textbf{{Theoretical vs.\\ measured resource use}} (Tesla T4, batch 1, 5 timed repetitions after 2 warm-ups, CUDA-synchronized). Size = stored bytes under the sparse-16 (mask bit + FP16 nonzeros) or packed (incl.\\ metadata) model, ratio relative to dense FP16 (2{{,}}944\\,MiB; tied embedding counted once). Compress = compression time (P3 includes its tuning grid; Q2/Q3 include AWQ scale search, the first Q2 run also the equivalence check). Peak = peak allocated GPU memory over prefill/decode; prefill 512/2{{,}}048 tokens; decode = 64-token greedy decode. All conditions run as dense FP16 (no sparse/low-bit kernels), so latency and memory are unchanged. Selection/calibration effort: {cost}.}}
\\label{{tab:t1-resources}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{adjustbox}}{{max width=\\linewidth}}
\\begin{{tabular}}{{llrrrrrrrr}}
\\toprule
 & & \\textbf{{Stored}} & \\textbf{{Size}} & \\textbf{{Compress}} & \\textbf{{Peak}} & \\textbf{{Prefill}} & \\textbf{{Prefill}} & \\textbf{{Decode}} & \\textbf{{Decode}} \\\\
\\textbf{{Condition}} & \\textbf{{Format}} & \\textbf{{(MiB)}} & \\textbf{{ratio}} & \\textbf{{(s)}} & \\textbf{{(MiB)}} & \\textbf{{512 (ms)}} & \\textbf{{2048 (ms)}} & \\textbf{{(ms/tok)}} & \\textbf{{vs FP16}} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{adjustbox}}
\\end{{table}}""")


def load_cases(R):
    qi = rj(R / "artifacts/qualitative_hellaswag_indices.json"); conds = {c: rj(R / "conditions" / f"{c}.json") for c in SHORT}; cases = []
    for o in qi["orders"]:
        d = {}
        for c, j in conds.items():
            e = [x for x in j["quality"]["hellaswag"]["per_example"] if x["order"] == o][0]; d[c] = e
        cases.append((o, d))
    return cases


def tab_qual(R, out):
    cases = load_cases(R); cfg = list(SHORT); rows = []
    for o, d in cases:
        f = d["fp16"]; cells = []
        for c in cfg:
            e = d[c]; s = "ABCD"[e["pred_norm"]]
            s = f"\\textbf{{{s}}}" if e["correct_norm"] else s
            if e["pred_norm"] != f["pred_norm"]: s = f"\\underline{{{s}}}"
            cells.append(s)
        rows.append(f"{o} & {'ABCD'[f['label']]} & " + " & ".join(cells) + " \\\\")
    write_tex(out, "tab_t1_qualitative", f"""\\begin{{table}}[!t]
\\centering
\\caption{{\\textbf{{Fixed HellaSwag cases}} (validation orders {', '.join(str(o) for o, _ in cases)}, drawn once with seed 6304 from the first 512 IDs before inspecting results): length-normalized prediction of each configuration on identical inputs. \\textbf{{Bold}} = correct; \\underline{{underlined}} = differs from FP16. Per-candidate log-likelihoods for the same cases are in Table~\\ref{{tab:t1-qual-full}} (Appendix).}}
\\label{{tab:t1-qualitative}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{3.5pt}}
\\begin{{tabular}}{{rc{'c' * len(cfg)}}}
\\toprule
\\textbf{{Order}} & \\textbf{{Gold}} & {' & '.join(f'\\textbf{{{SHORT[c]}}}' for c in cfg)} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}""")
    sel = ["fp16", "p2_50", "p3_50", "q2_int4", "q3_int4budget", "q3_int3budget"]; rows = []
    for o, d in cases:
        for c in sel:
            e = d[c]; ll = []
            for k, v in enumerate(e["ll"]):
                t = f"{v:.1f}".replace("-", "$-$")
                if k == e["label"]: t = f"\\textbf{{{t}}}"
                if k == e["pred_norm"]: t = f"\\underline{{{t}}}"
                ll.append(t)
            rows.append(f"{o if c == sel[0] else ''} & {SHORT[c]} & " + " & ".join(ll) + f" & {'ABCD'[e['pred']]} & {'ABCD'[e['pred_norm']]} \\\\")
        rows.append("\\midrule")
    write_tex(out, "tab_t1_qual_full_app", f"""\\begin{{table}}[!t]
\\centering
\\caption{{\\textbf{{Candidate log-likelihoods for the fixed HellaSwag cases}} (sum of token log-probabilities of each ending given the context; \\textbf{{bold}} = gold ending, \\underline{{underline}} = ending selected by acc\\_norm, i.e.\\ log-likelihood divided by the ending's character length).}}
\\label{{tab:t1-qual-full}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{rlrrrrcc}}
\\toprule
\\textbf{{Order}} & \\textbf{{Cond.}} & \\textbf{{A}} & \\textbf{{B}} & \\textbf{{C}} & \\textbf{{D}} & \\textbf{{acc}} & \\textbf{{acc\\_n}} \\\\
\\midrule
{chr(10).join(rows[:-1])}
\\bottomrule
\\end{{tabular}}
\\end{{table}}""")


# ---- appendix tables
def tab_struct(S, out):
    Sx = S.set_index("condition"); rows = []
    for c in ("p1_50", "p2_50", "p3_50", "s24_50"):
        r = Sx.loc[c]; rows.append(f"{LAB[c]} & {ppl(r.wiki_ppl)} & {ppl(r.c4_ppl)} & {pct(r.hs_diag_acc_norm)} & {r.calib_err_mean:.4f} \\\\")
    write_tex(out, "tab_t1_structured_app", f"""\\begin{{table}}[!t]
\\centering
\\caption{{\\textbf{{2:4 structured vs.\\ unstructured sparsity at 50\\%}} (same Wanda scores, same eligible-weight sparsity; HellaSwag acc\\_norm on the first 512 examples). Quality/representation study only: execution is dense FP16 and no sparse-tensor-core speedup is claimed.}}
\\label{{tab:t1-structured}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{lcccc}}
\\toprule
\\textbf{{Mask}} & \\textbf{{Wiki PPL}} & \\textbf{{C4 PPL}} & \\textbf{{HS acc\\_n (512)}} & \\textbf{{Calib.\\ err.}} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}""")


def tab_grid(R, out):
    v = {s: rj(R / f"artifacts/p3_alloc_{s}.json") for s in (50, 75)}; rows = []
    for M in sorted({r["M"] for r in v[50]["tuning_log"]}):
        for lam in sorted({r["lam"] for r in v[50]["tuning_log"]}):
            cells = []
            for s in (50, 75):
                r = [x for x in v[s]["tuning_log"] if x["M"] == M and x["lam"] == lam][0]; t = f"{r['dev_nll']:.3f}"
                cells.append(f"\\textbf{{{t}}}" if (M == v[s]["M"] and lam == v[s]["lam"]) else t)
            rows.append(f"{M} & {lam:.2f} & {cells[0]} & {cells[1]} \\\\")
    write_tex(out, "tab_t1_p3grid_app", f"""\\begin{{table}}[!t]
\\centering
\\caption{{\\textbf{{P3 development-set tuning grid}} (mean NLL on the 32 C4-train development sequences; all grid points retained, selected setting in bold). Uniform Wanda (P2) reference: {v[50]['dev_nll_uniform_wanda']:.3f} (50\\%) and {v[75]['dev_nll_uniform_wanda']:.3f} (75\\%). No held-out data were used for selection.}}
\\label{{tab:t1-p3grid}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{5pt}}
\\begin{{tabular}}{{ccrr}}
\\toprule
$M$ & $\\lambda$ & \\textbf{{Dev NLL, 50\\%}} & \\textbf{{Dev NLL, 75\\%}} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}""")


def tab_q3(R, out, nL):
    rows = []
    for b in (4, 3):
        v = rj(R / f"artifacts/q3_alloc_int{b}.json"); bits = np.array(v["bits"]).reshape(nL, 7)
        per = " & ".join(f"{np.mean(bits[:, k]):.2f}" for k in range(7))
        rows.append(f"INT{b} & \\num{{{v['total_bytes']}}} & {v['bits'].count(2)} / {v['bits'].count(3)} / {v['bits'].count(4)} / {v['bits'].count(8)} & {np.mean(v['bits']):.2f} & {per} \\\\")
    write_tex(out, "tab_t1_q3alloc_app", f"""\\begin{{table}}[!t]
\\centering
\\caption{{\\textbf{{Q3 mixed-precision allocations}} (196 projection units). Packed bytes equal the Q2 uniform budget exactly; counts of units at 2/3/4/8 bits; mean bit width per projection type over layers. Exact per-unit bit assignments are saved in \\texttt{{artifacts/q3\\_alloc\\_int*.json}}.}}
\\label{{tab:t1-q3alloc}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{adjustbox}}{{max width=\\linewidth}}
\\begin{{tabular}}{{lrccccccccc}}
\\toprule
\\textbf{{Budget}} & \\textbf{{Packed bytes}} & \\textbf{{\\#2/3/4/8}} & \\textbf{{Mean}} & {' & '.join(f'\\textbf{{{p}}}' for p in PSH)} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{adjustbox}}
\\end{{table}}""")


def tab_rq1(R, out):
    ws = rj(R / "artifacts/wanda_score_stats.json"); df = pd.DataFrame([{"proj": r["proj"], "ov": r["mag_wanda_overlap_50"], "corr": r["colmag_vs_actnorm_corr"], "mx": r["act_norm_max_over_mean"], "D7": r["D"]["7"]} for r in ws])
    g = df.groupby("proj").mean().reindex(PROJ); errs = {}
    for c in ("p1_50", "p2_50", "p1_75", "p2_75"):
        pu = rj(R / "conditions" / f"{c}.json")["per_unit"]; e = pd.Series({k: v["rel_err"] for k, v in pu.items() if not k.startswith("_")}); e.index = [i.split(".", 1)[1] for i in e.index]; errs[c] = e.groupby(level=0).mean().reindex(PROJ)
    rows = [f"{PSH[i]} & {pct(g.ov.iloc[i], 1)} & {g['corr'].iloc[i]:+.2f} & {g.mx.iloc[i]:.0f} & {g.D7.iloc[i] * 100:.2f} & {errs['p1_50'].iloc[i]:.3f} & {errs['p2_50'].iloc[i]:.3f} & {errs['p1_75'].iloc[i]:.3f} & {errs['p2_75'].iloc[i]:.3f} \\\\".replace("+-", "$-$") for i in range(7)]
    write_tex(out, "tab_t1_rq1_app", f"""\\begin{{table}}[!t]
\\centering
\\caption{{\\textbf{{Magnitude vs.\\ activation-aware ranking by projection type}} (mean over the 28 layers). Overlap: share of the 50\\% magnitude-pruned weights that Wanda also prunes; corr.: correlation between mean $|W|$ per input channel and calibration activation norm $\\|X_j\\|_2$; max/mean: ratio of largest to mean activation norm over input channels; $D$: share of Wanda scores above $7\\times$ their mean. Right: mean relative layer-output error $\\|(W-\\hat W)X\\|_F/\\|WX\\|_F$ of P1 and P2.}}
\\label{{tab:t1-rq1}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{3.5pt}}
\\begin{{adjustbox}}{{max width=\\linewidth}}
\\begin{{tabular}}{{lrrrr|rrrr}}
\\toprule
 & \\multicolumn{{4}}{{c|}}{{\\textbf{{Score statistics}}}} & \\multicolumn{{4}}{{c}}{{\\textbf{{Layer-output error}}}} \\\\
\\textbf{{Proj.}} & \\textbf{{Overlap (\\%)}} & \\textbf{{Corr.}} & \\textbf{{Max/mean}} & \\textbf{{$D$ (\\%)}} & \\textbf{{P1 50}} & \\textbf{{P2 50}} & \\textbf{{P1 75}} & \\textbf{{P2 75}} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{adjustbox}}
\\end{{table}}""")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results_dir", default="results/task1"); ap.add_argument("--out", default="latex_report/results/task1")
    ap.add_argument("--with_figures", action="store_true", help="also re-render the figures at NeurIPS column width as fig_t1_*.pdf/png (default: tables only)"); a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]; R = Path(a.results_dir); R = R if R.is_absolute() else root / R; out = Path(a.out); out = out if out.is_absolute() else root / out
    out.mkdir(parents=True, exist_ok=True)
    S = pd.DataFrame(rj(R / "summary.json")); boot = rj(R / "bootstrap_results.json"); M2 = pd.read_csv(R / "tables/mandatory/M2_matched_budget_checks.csv"); nL = rj(R / "artifacts/param_report.json")["n_units"] // 7
    if a.with_figures: fig_maps(R, out, nL); fig_calib(S, out); fig_curves(S, out)   # OPTIONAL paper-sized re-renders (fig_t1_*), only when asked for
    tab_main(S, out); tab_paired(boot, M2, out); tab_transfer(R, S, out); tab_resources(R, S, out); tab_qual(R, out)
    tab_struct(S, out); tab_grid(R, out); tab_q3(R, out, nL); tab_rq1(R, out)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
