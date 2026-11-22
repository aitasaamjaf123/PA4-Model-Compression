"""Builds every Task 2 figure/table from saved JSON.  python task2/plot_task2.py [--mode full] [--results_dir ...]
Main report -> results/task2/main_report ; appendix -> results/task2/appendix.  Each artefact is generated independently (one failure does not block the rest)."""
from __future__ import annotations
import argparse, glob, json, shutil, sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, POLICIES, POLICY_LABELS, DIST_BINS, Paths, load_json, get_mode

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
PC = {"fp16": "#444444", "sink_recent": "#1f77b4", "question_aware": "#ff7f0e", "tokenwise_int4": "#2ca02c", "kivi_int4": "#d62728", "hybrid": "#9467bd"}
MC = {"dense": "#1f77b4", "tiled": "#ff7f0e", "tiled_64": "#bcbd22", "sdpa": "#2ca02c"}
NAME_LABEL = {"dense_mixed": "Dense (mixed)", "dense_near": "Dense (near-only)", "window_near": "Window64 (near-only)", "window_mixed": "Window64 (mixed)",
              "linear_mixed": "Linear ELU+1 (mixed)", "dilated_mixed": "Local/dilated (mixed)", "b3_mixed": "B3 gated local+state (mixed)"}
NAME_COLOR = dict(zip(NAME_LABEL, ["#1f77b4", "#7f7f7f", "#2ca02c", "#17becf", "#d62728", "#ff7f0e", "#9467bd"]))


def savefig(fig, d, stem):
    fig.tight_layout()
    fig.savefig(d / f"{stem}.pdf"); fig.savefig(d / f"{stem}.png", dpi=200)
    plt.close(fig)


def save_table(df, d, stem, caption=""):
    df.to_csv(d / f"{stem}.csv", index=False)
    cols = list(df.columns)
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    fmt = lambda x: "" if (isinstance(x, float) and np.isnan(x)) else (f"{x:.4g}" if isinstance(x, (float, np.floating)) else esc(x))
    lines = [r"\begin{table}[t]\centering\scriptsize", r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule", " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    lines += [" & ".join(fmt(v) for v in r) + r" \\" for r in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", (r"\caption{" + esc(caption) + "}") if caption else "", r"\end{table}"]
    (d / f"{stem}.tex").write_text("\n".join(lines))


def guard(fn, *a):
    try:
        fn(*a)
        print("ok   ", fn.__name__)
    except FileNotFoundError as e:
        print("skip ", fn.__name__, "(missing input:", e, ")")
    except Exception:
        print("FAIL ", fn.__name__); traceback.print_exc()


# =============================================================== Part A
def _A(paths):
    return pd.DataFrame(load_json(paths.part_a / "results.json"))


def fig_A1(paths):
    df = _A(paths)
    df = df[df.method.isin(["dense", "tiled", "sdpa"])]
    panels = [("fwd_ms_mean", "Forward latency (ms)", True), ("fwdbwd_ms_mean", "Forward+backward latency (ms)", True),
              ("fwd_peak_alloc_MB", "Forward peak allocated (MB)", True), ("fwdbwd_peak_alloc_MB", "Forward+backward peak allocated (MB)", True)]
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.2))
    for r, dt in enumerate(("fp16", "fp32")):
        for c, (col, ttl, lg) in enumerate(panels):
            ax = axs[r, c]
            for m in ("dense", "tiled", "sdpa"):
                s = df[(df.method == m) & (df.dtype == dt)].sort_values("L")
                if col in s and s[col].notna().any():
                    ax.plot(s.L, s[col], "o-", color=MC[m], label={"dense": "Dense (explicit)", "tiled": "Tiled online-softmax (Python)", "sdpa": "PyTorch SDPA"}[m])
                oom = s[s.status.str.startswith("OOM")]
                for L in oom.L:
                    ax.axvline(L, color=MC[m], ls=":", alpha=0.5)
            ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(f"{ttl} [{dt}]", fontsize=8); ax.set_xlabel("sequence length L")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("A: exact causal attention (B=2,H=4,d=64). Dotted vertical line = OOM at that L. Peak memory = torch.cuda.max_memory_allocated.", fontsize=9)
    savefig(fig, paths.main, "fig_A1_latency_memory")


def table_A1(paths):
    df = _A(paths)
    be = load_json(paths.part_a / "backend_support.json")
    cols = ["method", "dtype", "L", "status", "sdpa_backend", "out_err_max", "out_err_mean", "dq_err_max", "dq_err_mean", "dk_err_max", "dk_err_mean", "dv_err_max", "dv_err_mean",
            "fwd_ms_mean", "fwdbwd_ms_mean", "fwd_peak_alloc_MB", "fwd_peak_reserved_MB", "fwdbwd_peak_alloc_MB", "fwdbwd_peak_reserved_MB", "ref_note"]
    out = df[[c for c in cols if c in df.columns]].copy()
    out.insert(len(out.columns), "unsupported_ops_summary", "")
    for dt, tab in be.items():
        for name, row in tab.items():
            for mode, v in row.items():
                if v != "supported":
                    out.loc[(out.method == "sdpa") & (out.dtype == dt), "unsupported_ops_summary"] += f"{name}/{mode}: {v}; "
    save_table(out, paths.main, "table_A1_errors_backends", "Output/gradient error vs dense FP32 reference, dispatched SDPA backend, OOM and unsupported operations.")
    rows = [dict(dtype=dt, backend=n, forward=r["forward"], forward_backward=r["forward_backward"]) for dt, t in be.items() for n, r in t.items()]
    save_table(pd.DataFrame(rows), paths.appendix, "table_A_backend_support", "Forced-backend support probe (B=2,H=4,L=1024,d=64).")


def fig_A_tiles(paths):
    df = _A(paths)
    df = df[df.method.isin(["tiled", "tiled_64"])]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for m, lab in (("tiled", "128x128 tiles"), ("tiled_64", "64x64 tiles")):
        for dt, ls in (("fp16", "-"), ("fp32", "--")):
            s = df[(df.method == m) & (df.dtype == dt)].sort_values("L")
            if "out_err_max" in s:
                axs[0].plot(s.L, s.out_err_max, "o" + ls, color=MC[m], label=f"{lab} {dt}")
            axs[1].plot(s.L, s.fwd_ms_mean, "o" + ls, color=MC[m], label=f"{lab} {dt}")
            axs[2].plot(s.L, s.fwdbwd_ms_mean, "o" + ls, color=MC[m], label=f"{lab} {dt}")
    for ax, t in zip(axs, ("max |output error| vs FP32 dense", "forward ms", "forward+backward ms")):
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(t); ax.set_xlabel("L")
    axs[0].legend(fontsize=7)
    savefig(fig, paths.appendix, "fig_A_tile_size_ablation")
    shutil.copy(paths.part_a / "causality.json", paths.appendix / "causality_perturbation_log.json")
    shutil.copy(paths.part_a / "edge_cases.json", paths.appendix / "edge_case_log.json")


# =============================================================== Part B
def load_runs(paths):
    rows = []
    for f in sorted(glob.glob(str(paths.runs_b / "*.json"))):
        rows.append(load_json(f))
    if not rows:
        raise FileNotFoundError("no Part B runs")
    return rows


def groups(runs):
    g = {}
    for r in runs:
        g.setdefault((r["name"], r["K"]), []).append(r)
    return g


def fig_B1_curves(paths):
    runs = load_runs(paths)
    g = groups(runs)
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9), sharey=True)
    for ci, K in enumerate((4, 8, 16)):
        ax = axs[ci]
        for (name, k), rs in g.items():
            if k != K:
                continue
            ups = [c["update"] for c in rs[0]["curve"]]
            regime = "mixed"
            A = np.array([[c["dev"][f"K{K}_{regime}"]["acc"] for c in r["curve"]] for r in rs])
            ax.errorbar(ups, A.mean(0), A.std(0), marker="o", ms=3, capsize=2, color=NAME_COLOR[name], label=f"{NAME_LABEL[name]} (n={len(rs)})")
        ax.axhline(1 / 64, color="k", ls=":", lw=0.8); ax.axhline(1 / K, color="k", ls="--", lw=0.8)
        ax.set_title(f"models trained at K={K}; dev accuracy on mixed regime, K={K}"); ax.set_xlabel("optimizer updates")
        ax.legend(fontsize=6)
    axs[0].set_ylabel("MQAR dev accuracy (mean±std over seeds)")
    fig.text(0.5, 0.0, "dotted = label-space chance 1/64, dashed = in-context chance 1/K. Near-only models are scored on the SAME mixed dev set (far queries unreachable for windows).", ha="center", fontsize=7)
    savefig(fig, paths.main, "fig_B1_learning_curves")
    # appendix: training loss + dev near/far panels
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for (name, k), rs in g.items():
        if k != 16:
            continue
        steps = [s for s, _ in rs[0]["train_loss"]]
        L = np.array([[l for _, l in r["train_loss"]] for r in rs])
        axs[0].plot(steps, L.mean(0), color=NAME_COLOR[name], label=NAME_LABEL[name])
        for reg, ls in (("near", "-"), ("far", "--")):
            ups = [c["update"] for c in rs[0]["curve"]]
            A = np.array([[c["dev"][f"K16_{reg}"]["acc"] for c in r["curve"]] for r in rs])
            axs[1].plot(ups, A.mean(0), ls, marker="o", ms=3, color=NAME_COLOR[name], label=f"{NAME_LABEL[name]} [{reg}]")
    axs[0].set_yscale("log"); axs[0].set_title("training loss, K=16 (50-update mean)"); axs[0].legend(fontsize=6)
    axs[1].set_title("dev accuracy near (solid) vs far (dashed), K=16"); axs[1].legend(fontsize=5, ncol=2)
    savefig(fig, paths.appendix, "fig_B_train_loss_and_near_far_curves")


def fig_B2_heatmap(paths):
    runs = load_runs(paths)
    g = groups(runs)
    bins = [f"[{a},{b})" for a, b in DIST_BINS]
    fig = plt.figure(figsize=(15, 4.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.15])
    for ci, K in enumerate((4, 8, 16)):
        ax = fig.add_subplot(gs[ci])
        names = [n for (n, k) in g if k == K]
        M = np.full((len(names), 4), np.nan)
        for i, n in enumerate(names):
            for j, b in enumerate(bins):
                v = [r["test"][f"K{K}_mixed"]["bins"][b]["acc"] for r in g[(n, K)]]
                M[i, j] = np.nan if v[0] is None else np.mean(v)
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for i in range(M.shape[0]):
            for j in range(4):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w" if M[i, j] < 0.6 else "k", fontsize=8)
        ax.set_xticks(range(4)); ax.set_xticklabels(bins, fontsize=7); ax.set_yticks(range(len(names)))
        ax.set_yticklabels([f"{NAME_LABEL[n]}\n[trained K={K}]" for n in names], fontsize=6); ax.set_title(f"test, mixed regime, K={K}"); ax.set_xlabel("source-query distance bin"); ax.grid(False)
    fig.colorbar(im, ax=fig.axes[:3], fraction=0.02)
    ax = fig.add_subplot(gs[3])
    labs, tr, te = [], [], []
    for K in (4, 8, 16):
        if ("dense_mixed", K) in g:
            labs.append(f"dense K={K}")
            te.append(np.mean([r["test_window_mask_only"][f"K{K}_mixed"]["acc"] for r in g[("dense_mixed", K)]]))
            tr.append(np.mean([r["test"][f"K{K}_mixed"]["acc"] for r in g[("dense_mixed", K)]]))
    x = np.arange(len(labs))
    ax.bar(x - 0.27, tr, 0.27, label="dense, no mask", color="#1f77b4")
    ax.bar(x, te, 0.27, label="dense + W=64 mask at TEST only", color="#ff7f0e")
    if ("window_mixed", 16) in g and "dense K=16" in labs:
        ax.bar(labs.index("dense K=16") + 0.27, np.mean([r["test"]["K16_mixed"]["acc"] for r in g[("window_mixed", 16)]]), 0.27, label="window W=64 trained (mixed, K=16)", color="#2ca02c")
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7); ax.set_ylim(0, 1.02); ax.set_title("train-vs-test W=64 mask (test, mixed)"); ax.legend(fontsize=6)
    savefig(fig, paths.main, "fig_B2_distance_load_heatmap")


def _b_row(name, K, rs, theory):
    f = lambda reg: np.array([r["test"][f"K{K}_{reg}"]["acc"] for r in rs])
    th = theory.get(rs[0]["kind"], {})
    return dict(model=NAME_LABEL[name], train_K=K, seeds=len(rs), params=rs[0]["params"], near_acc=f"{f('near').mean():.3f}±{f('near').std():.3f}", far_acc=f"{f('far').mean():.3f}±{f('far').std():.3f}",
                mixed_acc=f"{f('mixed').mean():.3f}±{f('mixed').std():.3f}", chance_label=1 / 64, chance_in_context=1 / K,
                test_loss_mixed=float(np.mean([r["test"][f"K{K}_mixed"]["loss"] for r in rs])),
                explicit_pairs_per_layer_T256=th.get("explicit_pairs_per_layer"), mean_accessible_positions=th.get("mean_accessible_positions_per_query"),
                state_bytes_per_layer_fp32=rs[0]["state_bytes_per_layer_fp32"], two_layer_receptive_field=th.get("receptive_field_2layers"),
                train_ms_per_update=float(np.mean([r["ms_per_update"] for r in rs])))


def table_B1(paths):
    runs = load_runs(paths)
    theory = {r["kind"]: r for r in load_json(paths.part_b / "theory_T256.json")["theory_T256"]}
    rows = [_b_row(n, K, rs, theory) for (n, K), rs in sorted(groups(runs).items())]
    for (n, K), rs in sorted(groups(runs).items()):
        if rs[0]["kind"] == "dense":
            f = lambda reg: np.array([r["test_window_mask_only"][f"K{K}_{reg}"]["acc"] for r in rs])
            rows.append(dict(model=f"Dense {n.split('_')[1]}-trained + W=64 mask at test only", train_K=K, seeds=len(rs), params=rs[0]["params"], near_acc=f"{f('near').mean():.3f}±{f('near').std():.3f}",
                             far_acc=f"{f('far').mean():.3f}±{f('far').std():.3f}", mixed_acc=f"{f('mixed').mean():.3f}±{f('mixed').std():.3f}", chance_label=1 / 64, chance_in_context=1 / K))
    df = pd.DataFrame(rows)
    sw = pd.DataFrame(load_json(paths.part_b / "inference_sweep.json"))
    Tmax = int(sw["T"].max())
    piv = sw[(sw["T"] == Tmax) & (sw.status == "ok")].set_index("impl")["ms_mean"].round(3).to_dict()
    df[f"inference_ms_at_T{Tmax}"] = df.model.map(lambda m: piv.get({"Dense (mixed)": "dense_sdpa_causal", "Window64 (near-only)": "window64_dense_mask", "Local/dilated (mixed)": "dilated_dense_mask",
                                                                                                    "Linear ELU+1 (mixed)": "linear_elu1_chunked_state", "B3 gated local+state (mixed)": "b3_gated_local_recurrent"}.get(m, ""), np.nan))
    save_table(df, paths.main, "table_B1_mqar_summary_resources", "MQAR test accuracy (mean±std over seeds) with chance baselines 1/64 and 1/K, theoretical pairs/state bytes at T=256, and measured forward-only time at the largest T.")


def fig_B_sweep(paths):
    sw = pd.DataFrame(load_json(paths.part_b / "inference_sweep.json"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for impl, s in sw.groupby("impl"):
        s = s[s.status == "ok"]
        axs[0].plot(s["T"], s.ms_mean, "o-", label=impl); axs[1].plot(s["T"], s.peak_alloc_MB, "o-", label=impl)
        for T in sw[(sw.impl == impl) & (sw.status != "ok")]["T"]:
            axs[0].plot([T], [np.nan], "x")
    for ax, t in zip(axs, ("forward-only latency (ms)", "peak allocated (MB)")):
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(t); ax.set_xlabel("T")
    axs[0].legend(fontsize=6)
    fig.suptitle("Forward-only sweep, fixed random q/k/v (B=2,H=4,dh=32). 'dense_mask' variants materialise TxT masks; chunked-state variants use true recurrent state.", fontsize=8)
    savefig(fig, paths.appendix, "fig_B_inference_scaling_sweep")


def table_B_seed(paths):
    runs = load_runs(paths)
    rows = []
    for r in runs:
        K = r["K"]
        rows.append(dict(model=NAME_LABEL[r["name"]], train_K=K, seed=r["seed"], params=r["params"], test_near=r["test"][f"K{K}_near"]["acc"], test_far=r["test"][f"K{K}_far"]["acc"],
                         test_mixed=r["test"][f"K{K}_mixed"]["acc"], test_loss_mixed=r["test"][f"K{K}_mixed"]["loss"], final_train_loss=r["train_loss"][-1][1],
                         window_mask_only_mixed=r.get("test_window_mask_only", {}).get(f"K{K}_mixed", {}).get("acc")))
    save_table(pd.DataFrame(rows), paths.appendix, "table_B_seed_breakdown", "Per-seed MQAR results.")
    b = load_json(paths.part_b / "b3_budget_check.json")
    save_table(pd.DataFrame([b]), paths.appendix, "table_B3_parameter_state_verification", "B3 parameter and state-byte verification.")
    pred = load_json(paths.part_b / "b3_prediction.json")
    (paths.appendix / "b3_prediction.txt").write_text(pred["prediction"] + "\n\nSelection rule: " + pred["selection_rule"])
    shutil.copy(paths.part_b / "mqar_invariants.json", paths.appendix / "mqar_invariants.json")
    shutil.copy(paths.part_b / "dense_gate.json", paths.appendix / "dense_gate.json")


def fig_B_far_vs_near(paths):  # extra diagnostic
    runs = load_runs(paths)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for (n, K), rs in groups(runs).items():
        near = np.mean([r["test"][f"K{K}_near"]["acc"] for r in rs]); far = np.mean([r["test"][f"K{K}_far"]["acc"] for r in rs])
        ax.scatter(near, far, color=NAME_COLOR[n], s=40); ax.annotate(f"{n.split('_')[0]}{'' if K == 16 else ''} K{K}", (near, far), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.axhline(1 / 64, color="k", ls=":"); ax.set_xlabel("near-regime test accuracy"); ax.set_ylabel("far-regime test accuracy"); ax.set_title("near vs far recall trade-off (each model at its trained K)")
    savefig(fig, paths.appendix, "fig_B_near_vs_far_tradeoff")


# =============================================================== Part C
def _S(paths):
    return load_json(paths.part_c / "summary.json")


def table_C1(paths):
    S = _S(paths)
    comp = {(c["a"], c["b"]): c for c in S["comparisons"]}
    rows = []
    ci = lambda d: f"{d['diff']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]"
    for p in POLICIES:
        x = S["policies"][p]
        r = dict(policy=POLICY_LABELS[p], acc_unconditional=x["acc"], acc_given_fp16_correct=x["acc_cond_ref_correct"], n_cond=x["n_cond"],
                 diff_vs_fp16_acc=ci(comp[(p, "fp16")]["acc"]) if (p, "fp16") in comp else "", answer_NLL=x["nll"], post_prefill_KL=x["kl_post"], teacher_forced_KL=x["kl_tf"],
                 evidence_fp16_retention=x["evidence_retained"], FP16_positions_mean=x["n_fp16_positions"], packed_bytes_mean=x["bytes"], pct_of_fp16_bytes=100 * x["frac_fp16"],
                 K_mse=x["k_mse"], V_mse=x["v_mse"])
        rows.append(r)
    df = pd.DataFrame(rows)
    df.attrs["n"] = S["n_prompts"]
    save_table(df, paths.main, "table_C1_matched_budget_fidelity", f"Matched INT4-byte budget, {S['n_prompts']} prompts. Diff = paired bootstrap mean difference [95% CI] ({S['comparisons'][0]['acc']['n_boot']} resamples).")
    cr = []
    for c in S["comparisons"]:
        cr.append(dict(a=POLICY_LABELS[c["a"]], b=POLICY_LABELS[c["b"]], acc_diff=ci(c["acc"]), acc_diff_given_ref_correct=ci(c["acc_cond"]) if "acc_cond" in c else "", nll_diff=ci(c["nll"])))
    save_table(pd.DataFrame(cr), paths.main, "table_C1b_paired_bootstrap_differences", "Paired bootstrap over prompts for all method contrasts.")
    save_table(pd.DataFrame([dict(cell=k, **v) for k, v in S["c1_fp16_cell_accuracy"].items()]), paths.appendix, "table_C1_fp16_cell_accuracy", "Full-cache retrieval accuracy per prompt cell (C1 requirement).")
    save_table(pd.DataFrame([S["length_audit"]]), paths.appendix, "table_C_length_audit", "Actual encoded lengths.")
    shutil.copy(paths.part_c / "c1_validation.json", paths.appendix / "c1_validation.json")


def fig_C1_cells(paths):
    S = _S(paths)
    facs = [("context_tokens", "context tokens"), ("evidence_position", "gold evidence location"), ("distractors", "distractor records")]
    fig, axs = plt.subplots(2, 3, figsize=(14, 6.2))
    for ci, (f, t) in enumerate(facs):
        vals = list(S["breakdown"][f].keys())
        for row, key in enumerate(("acc", "evidence_retained")):
            ax = axs[row, ci]
            plist = [p for p in POLICIES if (key == "acc" or S["breakdown"][f][vals[0]][p]["evidence_retained"] is not None)]
            w = 0.8 / len(plist)
            for i, p in enumerate(plist):
                ax.bar(np.arange(len(vals)) + i * w, [S["breakdown"][f][v][p][key] for v in vals], w, color=PC[p], label=POLICY_LABELS[p])
            ax.set_xticks(np.arange(len(vals)) + 0.4 - w / 2); ax.set_xticklabels([f"{v}\n(n={S['breakdown'][f][v]['fp16']['n']})" for v in vals]); ax.set_ylim(0, 1.05)
            ax.set_title(("exact-match accuracy" if key == "acc" else "gold-evidence tokens kept in FP16") + f" by {t}", fontsize=8)
    axs[0, 0].legend(fontsize=6)
    savefig(fig, paths.main, "fig_C1_cell_breakdowns")


def table_C2(paths):
    S = _S(paths)
    rows = []
    for p in POLICIES:
        x = S["policies"][p]
        rows.append(dict(section="end_to_end", policy=POLICY_LABELS[p], B="", L="", prefill_ms=x["prefill_ms"], scoring_ms=x["score_ms"], compress_ms=x["compress_ms"], decompress_ms=x["decompress_ms"],
                         question_suffix_ms=x["suffix_ms"], decode_total_ms=x["decode_ms"], packed_bytes_precontext=x["bytes"], live_total_bytes=x["live_total_bytes"], shared_decode_bytes=x["shared_decode_bytes"],
                         peak_alloc_MB=x["peak_alloc_MB"], peak_delta_MB_over_pre_policy=x["peak_delta_MB"]))
    for b in load_json(paths.part_c / "bench_pack.json"):
        rows.append(dict(section="microbench", policy=b["layout"], B=b["B"], L=b["L"], pack_ms=f"{b['pack_ms_mean']:.2f}±{b['pack_ms_std']:.2f}", unpack_ms=f"{b['unpack_ms_mean']:.2f}±{b['unpack_ms_std']:.2f}",
                         packed_bytes_precontext=b["serialized_bytes"], fp16_bytes=b["fp16_bytes"], fraction_of_fp16=b["fraction_of_fp16"],
                         decode_step_fp16_ms=f"{b['decode_step_fp16_ms_mean']:.2f}±{b['decode_step_fp16_ms_std']:.2f}", decode_step_unpack_sdpa_ms=f"{b['decode_step_unpack_plus_sdpa_ms_mean']:.2f}±{b['decode_step_unpack_plus_sdpa_ms_std']:.2f}", reps=b["reps"]))
    save_table(pd.DataFrame(rows), paths.main, "table_C2_systems_encode_decode", "Per-prompt means (end_to_end) and packed encode/decode microbenchmarks (microbench). Packed bytes are serialized tensors; peak_alloc is GPU allocation after dequantisation.")
    shutil.copy(paths.part_c / "qualitative_C_cases.json", paths.main / "qualitative_C_cases.json")


def table_C_recon(paths):
    S = _S(paths)
    rows = []
    for p, d in S["recon_per_layer"].items():
        for l in range(len(d["k_mse"])):
            rows.append(dict(policy=POLICY_LABELS[p], layer=l, K_mse=d["k_mse"][l], V_mse=d["v_mse"][l], K_cos=d["k_cos"][l], V_cos=d["v_cos"][l]))
    save_table(pd.DataFrame(rows), paths.appendix, "table_C_kv_reconstruction_errors", "Per-layer K/V reconstruction error of the context cache (mean over prompts).")


def fig_C_timeline(paths):
    rows = pd.DataFrame(load_json(paths.part_c / "memory_timeline.json"))
    ctxs = sorted(rows.ctx_target.unique())
    fig, axs = plt.subplots(1, len(ctxs), figsize=(7.5 * len(ctxs), 4.4), squeeze=False)
    comp = [("packed", "packed low-bit payload+metadata"), ("ctx_fp16", "context FP16 (kept tokens / residual)"), ("index", "int32 indices"), ("shared_fp16", "shared question+decode FP16")]
    cols = ["#9467bd", "#1f77b4", "#8c564b", "#7f7f7f"]
    for ci, ct in enumerate(ctxs):
        ax = axs[0, ci]
        sub = rows[rows.ctx_target == ct]
        steps = list(dict.fromkeys(sub.step))
        W = 0.13
        for i, p in enumerate(POLICIES):
            s = sub[sub.policy == p].set_index("step").loc[steps]
            bot = np.zeros(len(steps))
            for (k, lab), c in zip(comp, cols):
                ax.bar(np.arange(len(steps)) + i * W, s[k].values / 2**20, W, bottom=bot, color=c, alpha=0.35 + 0.1 * (i % 2), edgecolor="k", linewidth=0.3, label=lab if (i == 0) else None)
                bot += s[k].values / 2**20
        ax.set_xticks(np.arange(len(steps)) + 2.5 * W); ax.set_xticklabels(steps, rotation=20, fontsize=6, ha="right"); ax.set_ylabel("serialized live KV bytes (MiB)")
        ax.set_title(f"~{ct}-token context; bars left→right: " + ", ".join(POLICY_LABELS[p].split(" (")[0] for p in POLICIES), fontsize=6)
    axs[0, 0].legend(fontsize=6)
    savefig(fig, paths.appendix, "fig_C_kv_memory_timeline")


def fig_C_forest(paths):  # extra diagnostic
    S = _S(paths)
    cs = S["comparisons"]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(cs) + 1.2))
    for i, c in enumerate(cs):
        d = c["acc"]
        ax.errorbar(d["diff"], i, xerr=[[d["diff"] - d["lo"]], [d["hi"] - d["diff"]]], fmt="o", color="k", capsize=3)
    ax.set_yticks(range(len(cs))); ax.set_yticklabels([f"{POLICY_LABELS[c['a']].split(' (')[0]} − {POLICY_LABELS[c['b']].split(' (')[0]}" for c in cs], fontsize=7); ax.axvline(0, color="r", lw=0.8)
    ax.set_xlabel("paired accuracy difference, 95% bootstrap CI over prompts"); ax.invert_yaxis()
    savefig(fig, paths.appendix, "fig_C_paired_accuracy_forest")


def fig_C_kl_scatter(paths):  # extra diagnostic
    rows = [json.loads(l) for l in open(paths.part_c / "per_prompt.jsonl") if l.strip()]
    fig, ax = plt.subplots(figsize=(5.4, 4))
    for p in POLICIES[1:]:
        ax.scatter([r["policies"][p]["kl_post"] for r in rows], [r["policies"][p]["nll"] for r in rows], s=8, color=PC[p], alpha=0.6, label=POLICY_LABELS[p])
    ax.set_xscale("symlog", linthresh=1e-4); ax.set_xlabel("post-prefill KL(FP16 || policy)"); ax.set_ylabel("reference-answer NLL"); ax.legend(fontsize=6)
    savefig(fig, paths.appendix, "fig_C_kl_vs_nll_scatter")


def make_all(paths, cfg=None):
    for fn in (fig_A1, table_A1, fig_A_tiles, fig_B1_curves, fig_B2_heatmap, table_B1, fig_B_sweep, table_B_seed, fig_B_far_vs_near,
               table_C1, fig_C1_cells, table_C2, table_C_recon, fig_C_timeline, fig_C_forest, fig_C_kl_scatter):
        guard(fn, paths)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR)); ap.add_argument("--results_dir", default=str(DEFAULT_RESULTS_DIR)); ap.add_argument("--mode", default="full")
    a = ap.parse_args()
    make_all(Paths(a.data_dir, a.results_dir), get_mode(a.mode))
