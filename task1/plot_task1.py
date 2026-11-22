"""Figures and tables for Task 1, split into MANDATORY (assignment 'Required Evidence') and APPENDIX (recorded because the task text asks for it,
but not listed under Required Evidence).  python task1/plot_task1.py [--results_dir results/task1]"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 200, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})
PRUNE_FAM = ("p1", "p2", "p3", "s24"); QUANT_FAM = ("q1", "q2", "q3")
COL = dict(p1="#7a7a7a", p2="#1f77b4", p3="#d62728", s24="#2ca02c", q1="#7a7a7a", q2="#1f77b4", q3="#d62728", fp16="black")
LAB = dict(p1="P1 magnitude", p2="P2 Wanda", p3="P3 OWL-Wanda", s24="2:4 Wanda", q1="Q1 uniform RTN", q2="Q2 AWQ-style", q3="Q3 mixed AWQ", fp16="FP16")


def rj(p):
    with open(p) as f: return json.load(f)


def md_table(df, floatfmt="{:.4g}"):
    cols = list(df.columns); out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows(): out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r.values) + " |")
    return "\n".join(out)


def save_table(df, d, name, note=""):
    df.to_csv(d / f"{name}.csv", index=False); (d / f"{name}.md").write_text((f"_{note}_\n\n" if note else "") + md_table(df) + "\n")


def save_fig(fig, d, name):
    fig.tight_layout(); fig.savefig(d / f"{name}.png"); fig.savefig(d / f"{name}.pdf"); plt.close(fig)


def heat(ax, M, title, cmap="viridis", cbar_label="", norm=None, discrete=None):
    im = ax.imshow(M, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_yticks(range(len(C.PROJ_NAMES))); ax.set_yticklabels([p.replace("_proj", "") for p in C.PROJ_NAMES]); ax.set_xlabel("layer"); ax.set_title(title, fontsize=9); ax.grid(False)
    ax.set_xticks(range(0, M.shape[1], 3))
    cb = plt.colorbar(im, ax=ax, pad=0.01, fraction=0.03); cb.set_label(cbar_label)
    if discrete: cb.set_ticks(discrete)
    return im


def to_grid(vals, n_layers):
    return np.array(vals, dtype=float).reshape(n_layers, len(C.PROJ_NAMES)).T


def spearman(x, y):
    return float(pd.Series(x).rank().corr(pd.Series(y).rank())) if len(x) > 2 else float("nan")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results_dir", default="results/task1"); a = ap.parse_args()
    R = Path(a.results_dir)
    if not R.is_absolute(): R = (Path(__file__).resolve().parents[1] / R)
    for d in ("figures/mandatory", "figures/appendix", "tables/mandatory", "tables/appendix"): (R / d).mkdir(parents=True, exist_ok=True)
    FM, FA, TM, TA = R / "figures/mandatory", R / "figures/appendix", R / "tables/mandatory", R / "tables/appendix"
    S = pd.DataFrame(rj(R / "summary.json")); boot = rj(R / "bootstrap_results.json"); conds = {c: rj(R / "conditions" / f"{c}.json") for c in S.condition}
    art = R / "artifacts"; nL = None
    if (art / "param_report.json").exists(): nL = rj(art / "param_report.json")["n_units"] // 7
    nL = nL or 28

    # ======================================================= MANDATORY =======================================================
    # M1. compact summary with paired changes from the unchanged model
    m1 = S[["condition", "achieved_sparsity", "total_mb", "wiki_ppl", "d_wiki_ppl", "d_wiki_ppl_lo", "d_wiki_ppl_hi", "c4_ppl", "d_c4_ppl", "d_c4_ppl_lo", "d_c4_ppl_hi", "hs_n", "hs_acc", "hs_acc_norm", "hs_diag_acc_norm", "d_hs_acc_norm", "d_hs_acc_norm_lo", "d_hs_acc_norm_hi"]].copy()
    m1["ΔWiki PPL [95% CI]"] = [f"{r.d_wiki_ppl:+.3f} [{r.d_wiki_ppl_lo:+.3f}, {r.d_wiki_ppl_hi:+.3f}]" for r in m1.itertuples()]
    m1["ΔC4 PPL [95% CI]"] = [f"{r.d_c4_ppl:+.3f} [{r.d_c4_ppl_lo:+.3f}, {r.d_c4_ppl_hi:+.3f}]" for r in m1.itertuples()]
    m1["ΔHS acc_norm [95% CI]"] = [f"{r.d_hs_acc_norm:+.4f} [{r.d_hs_acc_norm_lo:+.4f}, {r.d_hs_acc_norm_hi:+.4f}]" for r in m1.itertuples()]
    m1 = m1[["condition", "achieved_sparsity", "total_mb", "wiki_ppl", "ΔWiki PPL [95% CI]", "c4_ppl", "ΔC4 PPL [95% CI]", "hs_n", "hs_acc", "hs_acc_norm", "ΔHS acc_norm [95% CI]"]]
    save_table(m1, TM, "M1_main_summary", "Paired changes vs the unchanged FP16 model (percentile bootstrap, 2,000 resamples; PPL: whole windows resampled, pooled NLL recomputed before exp; HellaSwag: examples resampled on the common subset). hs_n=2000 for full conditions, 512 for diagnostic ones.")

    # M2. matched-budget checks
    rows = []
    for s in (50, 75):
        c = conds.get(f"p3_{s}")
        if c and "p3" in c["extra"]: x = c["extra"]["p3"]; rows.append(dict(comparison=f"P3 vs P2/P1 @ {s}%", budget="zeroed eligible weights", target=x["target_zeros"], achieved=x["achieved_zeros"], ok=x["budget_match"], note=f"M={x['M']}, lambda={x['lam']}"))
    for b in (4, 3):
        c = conds.get(f"q3_int{b}budget")
        if c and "budget_check" in c: x = c["budget_check"]; rows.append(dict(comparison=f"Q3 vs Q2 INT{b}", budget="packed bytes (metadata + o_proj scales + FP16 excluded)", target=x["q2_uniform_packed_bytes"], achieved=x["q3_packed_bytes"], ok=x["within_budget"], note=f"slack {x['slack_bytes']} B"))
    save_table(pd.DataFrame(rows), TM, "M2_matched_budget_checks")

    # M3. bootstrap P3-P2 and Q3-Q2
    rows = []
    for k, r in boot.items():
        if r is None or "__minus__fp16" in k: continue
        for suite, nm in (("wikitext2", "WikiText-2 PPL"), ("c4_val", "C4-val PPL")): d = r[suite]["ppl_diff"]; rows.append(dict(pair=r["definition"], metric=nm, diff=d["point"], ci_lo=d["ci"][0], ci_hi=d["ci"][1], excludes_zero=(d["ci"][0] > 0 or d["ci"][1] < 0)))
        for key, nm in (("hs_acc", f"HellaSwag acc (n={r['hs_n_common']})"), ("hs_acc_norm", f"HellaSwag acc_norm (n={r['hs_n_common']})")): d = r[key]["diff"]; rows.append(dict(pair=r["definition"], metric=nm, diff=d["point"], ci_lo=d["ci"][0], ci_hi=d["ci"][1], excludes_zero=(d["ci"][0] > 0 or d["ci"][1] < 0)))
    save_table(pd.DataFrame(rows), TM, "M3_paired_bootstrap_P3-P2_Q3-Q2", "Negative PPL difference / positive accuracy difference favours the first method. Paired 95% percentile bootstrap, 2,000 resamples.")

    # M4. sensitivity + allocation figures
    p3 = {s: rj(art / f"p3_alloc_{s}.json") for s in (50, 75) if (art / f"p3_alloc_{s}.json").exists()}
    if p3:
        any_s = next(iter(p3)); fig, axs = plt.subplots(1, 1 + len(p3), figsize=(5.2 * (1 + len(p3)), 3.1)); axs = np.atleast_1d(axs)
        heat(axs[0], to_grid(p3[any_s]["D"], nL) * 100, f"P3 sensitivity: outlier ratio D (M={p3[any_s]['M']}, from {any_s}% run) [%]", "magma", "% of weights with S > M·mean")
        for ax, (s, v) in zip(axs[1:], p3.items()): heat(ax, to_grid(v["alloc"]["s_eff"], nL) * 100, f"P3 final sparsity @ {s}% global (λ={v['lam']}, M={v['M']}) [%]", "viridis", "% zeroed")
        save_fig(fig, FM, "M4_p3_sensitivity_and_sparsity_map")
    q3 = {b: rj(art / f"q3_alloc_int{b}.json") for b in (4, 3) if (art / f"q3_alloc_int{b}.json").exists()}
    if (art / "q3_sensitivity.json").exists() and q3:
        Es = rj(art / "q3_sensitivity.json"); units = [f"{l}.{n}" for l in range(nL) for n in C.PROJ_NAMES]
        sens = [np.log10(max(Es[u]["2"], 1e-30)) for u in units]; fig, axs = plt.subplots(1, 1 + len(q3), figsize=(5.2 * (1 + len(q3)), 3.1)); axs = np.atleast_1d(axs)
        heat(axs[0], to_grid(sens, nL), "Q3 sensitivity: log10 calibration output error at 2 bit (AWQ)", "magma", "log10 ||WX - ŴX||²")
        from matplotlib.colors import BoundaryNorm, ListedColormap
        cm = ListedColormap(["#d73027", "#fdae61", "#74add1", "#313695"]); nm = BoundaryNorm([1.5, 2.5, 3.5, 5, 9], cm.N)
        for ax, (b, v) in zip(axs[1:], q3.items()):
            im = ax.imshow(to_grid(v["bits"], nL), aspect="auto", cmap=cm, norm=nm, interpolation="nearest"); ax.grid(False); ax.set_yticks(range(7)); ax.set_yticklabels([p.replace("_proj", "") for p in C.PROJ_NAMES]); ax.set_xlabel("layer")
            ax.set_title(f"Q3 bit map, INT{b} budget", fontsize=9); cb = plt.colorbar(im, ax=ax, pad=0.01, fraction=0.03); cb.set_ticks([2, 3, 4, 8 - 0.5]); cb.set_ticklabels(["2", "3", "4", "8"])
        save_fig(fig, FM, "M5_q3_sensitivity_and_bit_map")

    # M5. calibration error vs held-out quality
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4)); rows = []
    for ax, (col, lab) in zip(axs, (("wiki_ppl", "WikiText-2 PPL"), ("c4_ppl", "C4-val PPL"), ("hs_diag_acc_norm", "HellaSwag acc_norm (first 512)"))):
        for fam in ("p1", "p2", "p3", "s24", "q1", "q2", "q3"):
            d = S[S.family == fam]
            if len(d): ax.scatter(d.calib_err_mean, d[col], c=COL[fam], marker="o" if fam in PRUNE_FAM else "s", label=LAB[fam], s=28)
        ax.set_xscale("log"); ax.set_xlabel("mean relative layer-output error (calibration tokens)"); ax.set_ylabel(lab)
        if "ppl" in col: ax.set_yscale("log")
        sub = S[S.family != "baseline"]; rows.append(dict(held_out_metric=lab, spearman_all=spearman(sub.calib_err_mean, sub[col]), spearman_pruning=spearman(sub[sub.family.isin(PRUNE_FAM)].calib_err_mean, sub[sub.family.isin(PRUNE_FAM)][col]), spearman_quant=spearman(sub[sub.family.isin(QUANT_FAM)].calib_err_mean, sub[sub.family.isin(QUANT_FAM)][col])))
    axs[0].legend(fontsize=6); save_fig(fig, FM, "M6_calibration_error_vs_heldout"); save_table(pd.DataFrame(rows), TM, "M6_calibration_error_vs_heldout_spearman", "Spearman rank correlation across conditions; for HellaSwag a NEGATIVE correlation means lower calibration error goes with higher accuracy.")
    # dev-selection transfer for P3 (does the dev criterion carry over?)
    rows = []
    for s, v in p3.items():
        for name in (f"p2_{s}", f"p3_{s}"):
            if name in conds: rows.append(dict(sparsity=s, condition=name, dev_nll=(v["dev_nll_uniform_wanda"] if name.startswith("p2") else v["dev_nll_selected"]), wiki_nll=conds[name]["quality"]["wikitext2"]["mean_nll"], c4_nll=conds[name]["quality"]["c4_val"]["mean_nll"], calib_err_mean=conds[name]["calib_err_mean"]))
    if rows: save_table(pd.DataFrame(rows), TM, "M7_dev_criterion_transfer", "Development-set NLL (selection criterion) vs held-out NLL: did the dev improvement carry over?")

    # M6. resource accounting
    base = S[S.condition == "fp16"].iloc[0]; rows = []
    for r in S.itertuples():
        rows.append(dict(condition=r.condition, achieved_sparsity=r.achieved_sparsity, representation=r.representation, packed_or_sparse_MB=r.total_mb, dense_fp16_MB=r.dense_fp16_bytes / 2 ** 20, theoretical_size_ratio=r.total_bytes / r.dense_fp16_bytes,
                         compress_s=r.compress_seconds, peak_alloc_MB=r.peak_mb, prefill_short_ms=r.prefill_short_ms, prefill_long_ms=r.prefill_long_ms, decode_ms_per_tok=r.decode_ms_per_token, measured_decode_ratio_vs_fp16=r.decode_ms_per_token / base.decode_ms_per_token if base.decode_ms_per_token else np.nan,
                         measured_peak_ratio_vs_fp16=r.peak_mb / base.peak_mb if base.peak_mb else np.nan))
    ov = rj(art / "overheads.json") if (art / "overheads.json").exists() else {}
    save_table(pd.DataFrame(rows), TM, "M8_resource_accounting", "All execution is dense FP16 (zero-masked / fake-quantized weights). Theoretical ratios come from the byte models; measured ratios show that no speedup or VRAM reduction is obtained without sparse / low-bit kernels.")
    save_table(pd.DataFrame([dict(item=k, value=v) for k, v in ov.items() if not isinstance(v, dict)]), TM, "M9_calibration_and_selection_cost")

    # M7. qualitative
    qi = rj(art / "qualitative_hellaswag_indices.json") if (art / "qualitative_hellaswag_indices.json").exists() else None
    if qi:
        main = [c for c in ("fp16", "p1_50", "p2_50", "p3_50", "q1_int4", "q2_int4", "q3_int4budget", "q1_int3", "q2_int3", "q3_int3budget") if c in conds]; lines = ["# Fixed HellaSwag qualitative cases\n"]
        for pos, o in zip(qi["indices"], qi["orders"]):
            lines.append(f"## HellaSwag order {o}\n")
            for c in main:
                ex = [e for e in conds[c]["quality"]["hellaswag"]["per_example"] if e["order"] == o]
                if ex: e = ex[0]; lines.append(f"- **{c}**: label={e['label']}, pred={e['pred']}, pred_norm={e['pred_norm']}, loglik=[{', '.join(f'{x:.2f}' for x in e['ll'])}]  {'✔' if e['correct_norm'] else '✘'}")
            lines.append("")
        (TM / "M10_qualitative_hellaswag.md").write_text("\n".join(lines))

    # ======================================================= APPENDIX =======================================================
    # A1/A2. quality vs sparsity / packed storage
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, (col, lab) in zip(axs, (("wiki_ppl", "WikiText-2 PPL"), ("c4_ppl", "C4-val PPL"), ("hs_diag_acc_norm", "HellaSwag acc_norm (first 512)"))):
        for fam in PRUNE_FAM:
            d = S[S.family == fam].sort_values("param"); ax.plot(d.param * 100, d[col], marker="o" if fam != "s24" else "*", ls="-" if fam != "s24" else "", c=COL[fam], label=LAB[fam], ms=8 if fam == "s24" else 5)
        ax.axhline(base[col], c="k", ls="--", lw=0.8, label="FP16"); ax.set_xlabel("global eligible-weight sparsity (%)"); ax.set_ylabel(lab)
        if "ppl" in col: ax.set_yscale("log")
    axs[0].legend(fontsize=7); save_fig(fig, FA, "A1_quality_vs_sparsity")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, (col, lab) in zip(axs, (("wiki_ppl", "WikiText-2 PPL"), ("c4_ppl", "C4-val PPL"), ("hs_diag_acc_norm", "HellaSwag acc_norm (first 512)"))):
        for fam in QUANT_FAM:
            d = S[S.family == fam].sort_values("total_mb"); ax.plot(d.total_mb, d[col], marker="o" if fam != "q3" else "D", c=COL[fam], label=LAB[fam], ls="-" if fam != "q3" else "")
        ax.scatter([base.total_mb], [base[col]], c="k", marker="X", s=50, label="FP16"); ax.set_xlabel("actual packed model size (MB, incl. metadata)"); ax.set_ylabel(lab)
        if "ppl" in col: ax.set_yscale("log")
    axs[0].legend(fontsize=7); save_fig(fig, FA, "A2_quality_vs_packed_storage")

    # A3. P3 tuning grids (including unsuccessful designs)
    rows = []
    for s, v in p3.items():
        rows += [dict(sparsity=s, M=r["M"], lam=r["lam"], dev_nll=r["dev_nll"], s_eff_min=r["s_eff_min"], s_eff_max=r["s_eff_max"], selected=(r["M"] == v["M"] and r["lam"] == v["lam"])) for r in v["tuning_log"]]
        rows.append(dict(sparsity=s, M="uniform", lam=0.0, dev_nll=v["dev_nll_uniform_wanda"], s_eff_min=s / 100, s_eff_max=s / 100, selected=False))
    if rows: save_table(pd.DataFrame(rows), TA, "A3_p3_dev_tuning_grid", "All development-set grid points retained (also unsuccessful ones). 'uniform' = P2 reference (not eligible for selection).")

    # A4. Wanda score statistics / RQ1
    if (art / "wanda_score_stats.json").exists():
        ws = pd.DataFrame(rj(art / "wanda_score_stats.json")); Ms = list(next(iter(ws.D)).keys())
        for M in Ms: ws[f"D_M{M}"] = ws.D.apply(lambda d: d[M])
        ws = ws.drop(columns=["D"]); save_table(ws, TA, "A4_wanda_score_statistics", "Per-projection Wanda score distribution summary, outlier ratios D(M), magnitude-vs-Wanda mask overlap at 50% and correlation of column |W| with activation norm.")
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.2)); g = ws.groupby("proj").mean(numeric_only=True).reindex(C.PROJ_NAMES)
        axs[0].bar(range(7), g[f"D_M{Ms[len(Ms)//2]}"] * 100); axs[0].set_title(f"outlier ratio D(M={Ms[len(Ms)//2]}) by projection [%]")
        axs[1].bar(range(7), g.mag_wanda_overlap_50 * 100); axs[1].set_title("overlap of magnitude and Wanda 50% masks [%]")
        axs[2].bar(range(7), g.act_norm_max_over_mean); axs[2].set_title("activation-norm max / mean (massive-activation channels)"); axs[2].set_yscale("log")
        for ax in axs: ax.set_xticks(range(7)); ax.set_xticklabels([p.replace("_proj", "") for p in C.PROJ_NAMES])
        save_fig(fig, FA, "A4_wanda_score_statistics")
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.2)); heat(axs[0], to_grid(ws.mag_wanda_overlap_50.values * 100, nL), "magnitude/Wanda mask overlap @50% [%]", "viridis"); heat(axs[1], to_grid(np.log10(ws.act_norm_max_over_mean.values), nL), "log10 (max/mean activation norm)", "magma")
        save_fig(fig, FA, "A4b_overlap_and_activation_outliers_maps")

    # A5. per-projection layer-output error (RQ1 / RQ2)
    rows = []
    for name, c in conds.items():
        if c["family"] == "baseline": continue
        for k, v in c["per_unit"].items():
            if k.startswith("_"): continue
            l, n = k.split(".", 1); rows.append(dict(condition=name, family=c["family"], param=c["param"], layer=int(l), proj=n, rel_err=v["rel_err"]))
    E = pd.DataFrame(rows)
    if len(E):
        E.to_csv(TA / "A5_per_projection_layer_output_error.csv", index=False)
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
        for fam, mk in (("p1", "o--"), ("p2", "o-"), ("p3", "o:")):
            d = E[E.family == fam].groupby(["condition", "param"]).rel_err.mean().reset_index().sort_values("param")
            if len(d): axs[0].plot(d.param * 100, d.rel_err, mk, c=COL[fam], label=LAB[fam])
        axs[0].set_yscale("log"); axs[0].set_xlabel("sparsity (%)"); axs[0].set_ylabel("mean relative layer-output error"); axs[0].legend()
        for fam, mk in (("q1", "s--"), ("q2", "s-")):
            d = E[E.family == fam].groupby(["condition", "param"]).rel_err.mean().reset_index().sort_values("param")
            if len(d): axs[1].plot(d.param, d.rel_err, mk, c=COL[fam], label=LAB[fam])
        axs[1].set_yscale("log"); axs[1].set_xlabel("bits"); axs[1].legend(); save_fig(fig, FA, "A5_mean_layer_error_vs_budget")
        piv = E[E.condition.isin(["p1_50", "p2_50", "p3_50", "q1_int4", "q2_int4", "q3_int4budget"])].pivot_table(index="proj", columns="condition", values="rel_err").reindex(C.PROJ_NAMES)
        save_table(piv.reset_index(), TA, "A5b_error_by_projection_type", "Mean relative layer-output error by projection type (RQ1/RQ2).")

    # A6. Q3 trajectory + bit histogram, A7 2:4 vs unstructured, A8 HS diag table, A9 reproducibility artifacts
    rows = [dict(budget=f"INT{b}", n_upgrades=v["n_upgrades"], bytes_budget=v["budget_bytes"], bytes_used=v["total_bytes"], **{f"n_{x}bit": v["bits"].count(x) for x in (2, 3, 4, 8)}, mean_bits=float(np.mean(v["bits"]))) for b, v in q3.items()]
    if rows: save_table(pd.DataFrame(rows), TA, "A6_q3_allocation_summary")
    d = S[S.condition.isin(["p2_50", "s24_50", "p3_50", "p1_50"])][["condition", "wiki_ppl", "c4_ppl", "hs_diag_acc", "hs_diag_acc_norm", "calib_err_mean", "total_mb"]]
    if len(d): save_table(d, TA, "A7_structured_2to4_vs_unstructured", "Quality/representation study only: dense FP16 execution, no sparse-tensor-core claims (T4 has none).")
    save_table(S[["condition", "hs_diag_n", "hs_diag_acc", "hs_diag_acc_norm"]], TA, "A8_hellaswag_diagnostic_subset_all_conditions")
    flips = []
    if "p2_50" in conds and "p3_50" in conds:
        a_, b_ = {e["order"]: e for e in conds["p2_50"]["quality"]["hellaswag"]["per_example"]}, {e["order"]: e for e in conds["p3_50"]["quality"]["hellaswag"]["per_example"]}
        flips += [dict(pair="p3_50 vs p2_50", order=o, label=a_[o]["label"], p2_pred_norm=a_[o]["pred_norm"], p3_pred_norm=b_[o]["pred_norm"]) for o in a_ if o in b_ and a_[o]["correct_norm"] != b_[o]["correct_norm"]][:25]
    if flips: save_table(pd.DataFrame(flips), TA, "A9_hellaswag_prediction_flips_p3_vs_p2")
    for nm in ("param_report", "pack_roundtrip", "awq_equivalence_check", "manifest_ids"):
        if (art / f"{nm}.json").exists(): (TA / f"A10_{nm}.json").write_text((art / f"{nm}.json").read_text())
    print("figures ->", R / "figures", "| tables ->", R / "tables")


if __name__ == "__main__":
    main()
