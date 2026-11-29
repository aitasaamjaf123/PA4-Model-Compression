# Task 1 LaTeX bundle

1. Copy the folder `results/task1/` next to your `main.tex` (it only contains the assets below).
2. Paste/`\input` `task1_snippets.tex` (main-text part into Results, the last part into the appendix). Your preamble already has every package needed (graphicx, booktabs, adjustbox, siunitx, amsmath).

| Assignment item | Where | File(s) |
|---|---|---|
| **MAIN TEXT -- Required Evidence** | | |
| Two perplexity suites + HellaSwag, paired change from FP16, all P/Q conditions | Table | `tab_t1_main.tex` |
| Matched-budget checks + paired 95% bootstrap P3-P2, Q3-Q2 | Table | `tab_t1_paired.tex` |
| Sensitivity visualisation per adaptive method + final sparsity / bit maps | Figure | `M4_p3_sensitivity_and_sparsity_map.pdf`, `M5_q3_sensitivity_and_bit_map.pdf` |
| Calibration error vs held-out quality | Figure + table | `M6_calibration_error_vs_heldout.pdf`, `tab_t1_transfer.tex` (dev-criterion transfer + Spearman) |
| Resource accounting (sparsity, bytes, format, compress/calibration time, peak memory, latency, theory vs measured) | Table | `tab_t1_resources.tex` |
| Qualitative HellaSwag cases | Table | `tab_t1_qualitative.tex` (scores: appendix `tab_t1_qual_full_app.tex`) |
| **APPENDIX -- asked in the manual, not in Required Evidence** | | |
| Step 9: quality vs sparsity / packed bytes | Figures | `A1_quality_vs_sparsity.pdf`, `A2_quality_vs_packed_storage.pdf` |
| Step 8: 2:4 vs unstructured | Table | `tab_t1_structured_app.tex` |
| Step 4/9 + "retain unsuccessful designs": P3 dev tuning grid | Table | `tab_t1_p3grid_app.tex` |
| Step 7: exact Q3 bit assignment (summary) | Table | `tab_t1_q3alloc_app.tex` |
| RQ1: magnitude vs activation vs removal impact | Table | `tab_t1_rq1_app.tex` |

Figures are the original, unmodified outputs of the Kaggle run. All `.tex` tables are pure re-formatting of the saved result files (no new numbers).
Optional: the original 3-panel figures are 12-15 in wide, so their text is small at column width. `python task1/make_report_assets.py --with_figures` (run in the repo with `results/task1` present) writes column-width versions `fig_t1_maps`, `fig_t1_calib_vs_heldout`, `fig_t1_quality_curves_app` (.pdf/.png) into `latex_report/results/task1/`; swap them in only if you want them.
