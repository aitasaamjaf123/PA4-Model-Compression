"""Regenerates the Task 2 report figures at NeurIPS column width (5.5 in) from the saved results of the Kaggle run.

    python make_report_figures.py --results_dir path/to/task2 --out_dir task2_report/figures

--results_dir is the folder that contains part_a/, part_b/, part_c/ (i.e. the unzipped `task2/` folder of your results zip).
Needs only numpy, pandas, matplotlib. Reads JSON only (no GPU). Writes <name>.pdf and <name>.png for every figure below.

Why these figures are regenerated (problems in the originals produced by plot_task2.py):
  fig_A1_latency_memory      2x4 panels at 15 in wide -> ~3 pt text once scaled to the 5.5 in column. Now 2x2 (dtype = line style), column width.
  fig_B1_learning_curves     panel titles overlapped/clipped; near-only models were scored on the mixed set (curve sat at the near-fraction, hiding that they learned).
                             Now: dev accuracy on each model's TRAINING regime, short titles, shared legend.
  fig_B2_distance_load_heatmap  colorbar covered the K=16 panel, 4th panel title clipped. Now: two heatmaps + horizontal colorbar, no overlaps.
  fig_C1_cell_breakdowns     legend covered bars; zero-accuracy bars (token-wise INT4) were invisible. Now: legend below, zeros annotated.
  fig_C_qualitative_masks    NEW: FP16 token-selection masks + gold-evidence span for the 4 fixed qualitative prompts (manual asks for token-selection masks).
  fig_A_tile_size_ablation, fig_B_inference_scaling_sweep   appendix, resized to column width.
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, ScalarFormatter

W = 5.5  # NeurIPS text width in inches
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.1, "lines.markersize": 2.8, "figure.dpi": 150, "pdf.fonttype": 42})

DIST_BINS = ((0, 32), (32, 64), (64, 128), (128, 256))
BIN_LABELS = [f"[{a},{b})" for a, b in DIST_BINS]
POLICIES = ("fp16", "sink_recent", "question_aware", "tokenwise_int4", "kivi_int4", "hybrid")
PLABEL = {"fp16": "Full FP16", "sink_recent": "Sink+Recent", "question_aware": "Question-aware", "tokenwise_int4": "Token-wise INT4",
          "kivi_int4": "KIVI-style INT4", "hybrid": "Hybrid FP16+INT2"}
PCOL = {"fp16": "#555555", "sink_recent": "#0072B2", "question_aware": "#E69F00", "tokenwise_int4": "#009E73", "kivi_int4": "#D55E00", "hybrid": "#CC79A7"}
# name -> (label, colour, linestyle, marker)
MODEL = {"dense_mixed": ("Dense (mixed)", "#0072B2", "-", "o"), "dense_near": ("Dense (near-only)", "#000000", "-", "^"),
         "window_near": ("Window-64 (near-only)", "#009E73", "-", "s"), "window_mixed": ("Window-64 (mixed)", "#56B4E9", "--", "D"),
         "dilated_mixed": ("Local/dilated (mixed)", "#E69F00", "-", "v"), "linear_mixed": ("Linear ELU+1 (mixed)", "#D55E00", "-", "P"),
         "b3_mixed": ("B3 gated local+state (mixed)", "#CC79A7", "-", "X")}
SHORT = {"dense_mixed": "Dense (mix)", "dense_near": "Dense (near)", "window_near": "Win64 (near)", "window_mixed": "Win64 (mix)",
         "dilated_mixed": "Local/dilated", "linear_mixed": "Linear", "b3_mixed": "B3"}


def load(path):
    with open(path) as f:
        return json.load(f)


def load_runs(R):
    runs = [load(f) for f in sorted(glob.glob(str(Path(R) / "part_b" / "runs" / "*.json")))]
    if not runs:
        raise FileNotFoundError("no Part B run files under part_b/runs")
    return runs


def group_runs(runs):
    g = {}
    for r in runs:
        g.setdefault((r["name"], r["K"]), []).append(r)
    return g


def save(fig, out, name):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def log2_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(ticks))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())


# ----------------------------------------------------------------------------------------------------------- A1
def fig_A1(R, out):
    df = pd.DataFrame(load(Path(R) / "part_a" / "results.json"))
    df = df[df.method.isin(["dense", "tiled", "sdpa"])]
    col = {"dense": "#0072B2", "tiled": "#E69F00", "sdpa": "#009E73"}
    lab = {"dense": "Dense (explicit)", "tiled": "Tiled online-softmax (Python)", "sdpa": "PyTorch SDPA"}
    panels = [("fwd_ms_mean", "(a) forward latency [ms]"), ("fwdbwd_ms_mean", "(b) forward+backward latency [ms]"),
              ("fwd_peak_alloc_MB", "(c) forward peak allocated [MB]"), ("fwdbwd_peak_alloc_MB", "(d) forward+backward peak allocated [MB]")]
    Ls = sorted(df.L.unique())
    fig, axs = plt.subplots(2, 2, figsize=(W, 3.0))
    for ax, (c, title) in zip(axs.ravel(), panels):
        for m in ("dense", "tiled", "sdpa"):
            for dt, ls, mk in (("fp16", "-", "o"), ("fp32", "--", "s")):
                s = df[(df.method == m) & (df.dtype == dt) & df[c].notna()].sort_values("L")
                if len(s):
                    ax.plot(s.L, s[c], ls=ls, marker=mk, color=col[m])
        ax.set_yscale("log")
        log2_axis(ax, Ls)
        ax.set_title(title, loc="left")
        ax.set_xlabel("sequence length $L$")
    oom = df[df.status.astype(str).str.startswith("OOM")]
    if len(oom):
        txt = "OOM: " + "; ".join(f"{r.method} {r.dtype} L={int(r.L)} ({r.status.split('_')[-1]})" for r in oom.itertuples())
        axs[1, 0].text(0.02, 0.97, txt, transform=axs[1, 0].transAxes, fontsize=5, va="top", color="#aa0000")
        axs[1, 1].text(0.02, 0.97, txt, transform=axs[1, 1].transAxes, fontsize=5, va="top", color="#aa0000")
    handles = [Line2D([], [], color=col[m], label=lab[m]) for m in ("dense", "tiled", "sdpa")]
    handles += [Line2D([], [], color="k", ls="-", marker="o", label="FP16"), Line2D([], [], color="k", ls="--", marker="s", label="FP32")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=0.8, w_pad=0.8)
    save(fig, out, "fig_A1_latency_memory")


# ----------------------------------------------------------------------------------------------------------- B1
def fig_B1(R, out):
    g = group_runs(load_runs(R))
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.15), sharey=True)
    seen = []
    for ax, K in zip(axs, (4, 8, 16)):
        for name in MODEL:
            if (name, K) not in g:
                continue
            rs = g[(name, K)]
            regime = rs[0]["train_regime"]
            ups = [c["update"] for c in rs[0]["curve"]]
            A = np.array([[c["dev"][f"K{K}_{regime}"]["acc"] for c in r["curve"]] for r in rs])
            label, colr, ls, mk = MODEL[name]
            ax.plot(ups, A.mean(0), color=colr, ls=ls, marker=mk, label=label)
            ax.fill_between(ups, A.mean(0) - A.std(0), A.mean(0) + A.std(0), color=colr, alpha=0.18, linewidth=0)
            if name not in seen:
                seen.append(name)
        ax.axhline(1 / 64, color="0.4", ls=":", lw=0.8)
        ax.axhline(1 / K, color="0.4", ls="--", lw=0.8)
        ax.set_title(f"trained at $K={K}$")
        ax.set_xlabel("optimizer updates")
        ax.set_xticks([500, 1500, 3000, 4500])
        ax.set_ylim(-0.02, 1.04)
    axs[0].set_ylabel("dev accuracy (own training regime)")
    handles = [Line2D([], [], color=MODEL[n][1], ls=MODEL[n][2], marker=MODEL[n][3], label=MODEL[n][0]) for n in MODEL if n in seen]
    handles += [Line2D([], [], color="0.4", ls=":", label="chance 1/64"), Line2D([], [], color="0.4", ls="--", label="in-context chance 1/$K$")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=0.8)
    save(fig, out, "fig_B1_learning_curves")


# ----------------------------------------------------------------------------------------------------------- B2
def fig_B2(R, out):
    g = group_runs(load_runs(R))

    def vals(rs, K, key):
        return [float(np.mean([r[key][f"K{K}_mixed"]["bins"][b]["acc"] for r in rs])) for b in BIN_LABELS]

    left, right = [], []
    for K in (4, 8, 16):
        for name in ("dense_mixed", "dense_near", "window_near", "window_mixed", "linear_mixed", "dilated_mixed", "b3_mixed"):
            if (name, K) in g:
                left.append((f"{SHORT[name]}, K={K}", vals(g[(name, K)], K, "test"), K))
        for name in ("dense_mixed", "dense_near"):
            if (name, K) in g and "test_window_mask_only" in g[(name, K)][0]:
                right.append((f"{SHORT[name]} + W64 mask (test only), K={K}", vals(g[(name, K)], K, "test_window_mask_only"), K))
        for name in ("window_near", "window_mixed"):
            if (name, K) in g:
                right.append((f"{SHORT[name]} trained, K={K}", vals(g[(name, K)], K, "test"), K))
    fig = plt.figure(figsize=(W, 3.35))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.045], hspace=0.55, wspace=0.95)
    im = None
    for ci, (rows, title) in enumerate(((left, "(a) each model at its trained $K$"), (right, "(b) $W{=}64$ mask: test-only vs trained"))):
        ax = fig.add_subplot(gs[0, ci])
        M = np.array([r[1] for r in rows])
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5, color="w" if M[i, j] < 0.55 else "k")
        for i in range(1, len(rows)):
            if rows[i][2] != rows[i - 1][2]:
                ax.axhline(i - 0.5, color="w", lw=1.6)
        ax.set_xticks(range(4))
        ax.set_xticklabels(BIN_LABELS, fontsize=5.5)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows], fontsize=5.5)
        ax.tick_params(length=0)
        ax.grid(False)
        ax.set_title(title, loc="left", fontsize=6.5)
        ax.set_xlabel("source-query distance bin")
    cax = fig.add_subplot(gs[1, :])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=5.5)
    cb.set_label("test accuracy (mixed regime, 1,024 sequences per K)", fontsize=6)
    save(fig, out, "fig_B2_distance_load_heatmap")


# ----------------------------------------------------------------------------------------------------------- C1
ORDER = {"context_tokens": ["2048", "4096"], "evidence_position": ["start", "middle", "end"], "distractors": ["0", "2", "8"]}
TITLE = {"context_tokens": "context tokens (nominal)", "evidence_position": "gold evidence location", "distractors": "distractor records"}


def fig_C1(R, out):
    S = load(Path(R) / "part_c" / "summary.json")
    fig, axs = plt.subplots(2, 3, figsize=(W, 3.0))
    for ci, fac in enumerate(ORDER):
        vals = ORDER[fac]
        for ri, key in enumerate(("acc", "evidence_retained")):
            ax = axs[ri, ci]
            plist = [p for p in POLICIES if key == "acc" or S["breakdown"][fac][vals[0]][p][key] is not None]
            w = 0.8 / len(plist)
            for i, p in enumerate(plist):
                ys = [S["breakdown"][fac][v][p][key] for v in vals]
                xs = np.arange(len(vals)) + i * w
                ax.bar(xs, ys, w, color=PCOL[p], linewidth=0)
                for x, y in zip(xs, ys):
                    if y == 0:
                        ax.text(x, 0.015, "0", ha="center", va="bottom", fontsize=5, color=PCOL[p], fontweight="bold")
            ax.set_xticks(np.arange(len(vals)) + 0.4 - w / 2)
            ax.set_xticklabels([f"{v}\n(n={S['breakdown'][fac][v]['fp16']['n']})" for v in vals], fontsize=5.5)
            ax.set_ylim(0, 1.05)
            ax.set_title(("accuracy" if key == "acc" else "gold evidence kept in FP16") + f" by {TITLE[fac]}", fontsize=5.8, loc="left")
            if ci == 0:
                ax.set_ylabel("exact match" if key == "acc" else "fraction of evidence tokens")
    handles = [Patch(color=PCOL[p], label=PLABEL[p]) for p in POLICIES]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02), columnspacing=0.9, handlelength=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.9, w_pad=0.6)
    save(fig, out, "fig_C1_cell_breakdowns")


# ----------------------------------------------------------------------------------------------------------- qualitative masks (new)
def fig_C_masks(R, out, nbins=320):
    Q = load(Path(R) / "part_c" / "qualitative_C_cases.json")
    pols = ("sink_recent", "question_aware", "hybrid")
    names = ["Sink+Recent", "Question-aware", "Hybrid (FP16 part)"]
    fig, axs = plt.subplots(len(Q), 1, figsize=(W, 2.35))
    axs = np.atleast_1d(axs)
    for k, (ax, e) in enumerate(zip(axs, Q)):
        L = e["L_ctx"]
        rows = []
        for p in pols:
            m = np.frombuffer(e["policies"][p]["fp16_token_mask"].encode(), dtype=np.uint8) - 48
            rows.append([c.mean() for c in np.array_split(m, nbins)])
        ax.imshow(np.array(rows), aspect="auto", cmap="Blues", vmin=0, vmax=1, extent=(0, L, 3, 0), interpolation="nearest")
        a, b = e["evidence_token_span"]
        ax.axvline((a + b) / 2, color="#cc0000", lw=0.7, ls="--")
        ax.plot([(a + b) / 2], [3.0], marker="^", color="#cc0000", ms=3.5, clip_on=False)
        ax.set_yticks([0.5, 1.5, 2.5])
        ax.set_yticklabels(names, fontsize=5)
        ax.set_xlim(0, L)
        ax.tick_params(length=1.5, labelsize=5)
        ax.grid(False)
        ax.set_title(f"{e['id']}  ($L_{{ctx}}={L}$, gold {e['code']})", fontsize=5.5, loc="left", pad=1.5)
        if k < len(Q) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("context token position (dark = kept in FP16; red = gold evidence span)", fontsize=6)
    fig.tight_layout(h_pad=0.5)
    save(fig, out, "fig_C_qualitative_masks")


# ----------------------------------------------------------------------------------------------------------- appendix
def fig_A_tiles(R, out):
    df = pd.DataFrame(load(Path(R) / "part_a" / "results.json"))
    df = df[df.method.isin(["tiled", "tiled_64"])]
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.95))
    spec = (("out_err_max", "max |output error| vs FP32 dense"), ("fwd_ms_mean", "forward latency [ms]"), ("fwdbwd_ms_mean", "forward+backward latency [ms]"))
    for ax, (c, t) in zip(axs, spec):
        for m, colr, lab in (("tiled", "#E69F00", "128x128 tiles"), ("tiled_64", "#56B4E9", "64x64 tiles")):
            for dt, ls, mk in (("fp16", "-", "o"), ("fp32", "--", "s")):
                s = df[(df.method == m) & (df.dtype == dt) & df[c].notna()].sort_values("L")
                if len(s):
                    ax.plot(s.L, s[c], ls=ls, marker=mk, color=colr)
        ax.set_yscale("log")
        log2_axis(ax, sorted(df.L.unique()))
        ax.tick_params(axis="x", labelsize=5)
        ax.set_title(t, fontsize=6, loc="left")
        ax.set_xlabel("$L$")
    handles = [Line2D([], [], color="#E69F00", label="128x128 tiles"), Line2D([], [], color="#56B4E9", label="64x64 tiles"),
               Line2D([], [], color="k", ls="-", marker="o", label="FP16"), Line2D([], [], color="k", ls="--", marker="s", label="FP32")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.7)
    save(fig, out, "fig_A_tile_size_ablation")


def fig_B_sweep(R, out):
    sw = pd.DataFrame(load(Path(R) / "part_b" / "inference_sweep.json"))
    sw = sw[sw.status == "ok"]
    style = {"dense_sdpa_causal": ("Dense SDPA (causal)", "#0072B2", "-"), "window64_dense_mask": ("Window-64, masked dense", "#009E73", "--"),
             "window64_blocked_banded": ("Window-64, block-banded", "#009E73", "-"), "dilated_dense_mask": ("Dilated, masked dense", "#E69F00", "--"),
             "linear_elu1_chunked_state": ("Linear ELU+1, chunked state", "#D55E00", "-"), "b3_gated_local_recurrent": ("B3 local+recurrent state", "#CC79A7", "-")}
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.2))
    for impl, (lab, colr, ls) in style.items():
        s = sw[sw.impl == impl].sort_values("T")
        if len(s):
            axs[0].plot(s["T"], s.ms_mean, ls=ls, marker="o", color=colr, label=lab)
            axs[1].plot(s["T"], s.peak_alloc_MB, ls=ls, marker="o", color=colr)
    for ax, t in zip(axs, ("forward-only latency [ms]", "peak allocated [MB]")):
        ax.set_yscale("log")
        log2_axis(ax, sorted(sw["T"].unique()))
        ax.set_title(t, fontsize=6.5, loc="left")
        ax.set_xlabel("sequence length $T$")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=0.8)
    save(fig, out, "fig_B_inference_scaling_sweep")


ALL = {"A1": fig_A1, "B1": fig_B1, "B2": fig_B2, "C1": fig_C1, "masks": fig_C_masks, "tiles": fig_A_tiles, "sweep": fig_B_sweep}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True, help="folder containing part_a/, part_b/, part_c/")
    ap.add_argument("--out_dir", default="task2_report/figures")
    ap.add_argument("--only", nargs="*", choices=list(ALL), help="subset of figures to (re)generate")
    a = ap.parse_args()
    for key in (a.only or list(ALL)):
        try:
            ALL[key](a.results_dir, a.out_dir)
        except Exception as ex:  # keep going so one failure does not block the rest
            import traceback
            print(f"FAILED {key}: {ex!r}")
            traceback.print_exc()
