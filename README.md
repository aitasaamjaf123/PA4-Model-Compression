# EE-5102 / CS-6304 – Programming Assignment 4

Task 1 (model compression: pruning + quantization of `Qwen/Qwen2.5-1.5B`) is implemented. `task2/` and `task3/` are placeholders.

```
atml-pa4/
├── kaggle_task1.py        # single entry point for Kaggle (--mode smoke | full)
├── setup_kaggle.sh        # clones data repo, pins transformers/huggingface_hub, runs setup_data.py --public
├── requirements.txt  .gitignore
├── task1/
│   ├── config.py          # constants, manifest paths/keys, condition list, smoke overrides
│   ├── pure_utils.py      # torch-free: byte formulas, bit packing, P3 allocator, Q3 knapsack, bootstrap (unit-tested)
│   ├── accounting.py      # eligible/excluded/tied parameter accounting, dense/sparse/packed storage, latency+memory benchmark
│   ├── eval_utils.py      # manifest loading, calibration capture, perplexity, HellaSwag (lm-eval conventions)
│   ├── pruning.py         # P1, P2 (Wanda), P3 (OWL outlier ratio + linear allocation), 2:4
│   ├── quantization.py    # Q1 RTN-style group quantizer, Q2 AWQ-style scaling + folding, shared by Q3
│   ├── run_task1.py       # driver (resumable, per-condition JSON checkpoints)
│   └── plot_task1.py      # mandatory + appendix figures/tables
├── tests/test_pure_utils.py
├── task2/  task3/         # placeholders
└── results/task1/         # conditions/*.json (per-window NLL, per-example HellaSwag), artifacts/, summary.csv, bootstrap_results.json, figures/, tables/
```

## Reproduce on Kaggle

Notebook settings: **Accelerator = GPU (T4/P100), Internet = On.**

```bash
cd /kaggle/working
git clone https://github.com/aitasaamjaf123/<repo-name>.git atml-pa4      # this repo
python atml-pa4/kaggle_task1.py --mode smoke    # tiny end-to-end check -> results/task1_smoke
python atml-pa4/kaggle_task1.py --mode full     # real run              -> results/task1
```

`kaggle_task1.py` clones `https://github.com/AbDu11aHHH/atml-pa4-datasets.git` to `/kaggle/working/atml-pa4-datasets`, installs `transformers==4.57.1` / `huggingface_hub==0.36.2` (torch is left alone), runs `python scripts/setup_data.py --public` once, runs the unit tests, then `task1/run_task1.py` and `task1/plot_task1.py`.
Manual equivalent: `bash atml-pa4/setup_kaggle.sh && cd atml-pa4 && python task1/run_task1.py --data_dir ../atml-pa4-datasets && python task1/plot_task1.py`.
The run is resumable (finished conditions are skipped; `--force` recomputes; `--only fp16,p2_50` runs a subset; `--skip_timing`). Keep `atml-pa4-datasets/data/local_source_revisions.json` – it pins the dataset/model commits and is read by the code (`model_base` revision).

`--smoke` shrinks calibration (8 seqs), dev (4), perplexity (4 windows/suite), HellaSwag (16 / 8 diagnostic), the P3 grid, and timing lengths, but still runs **every** condition and code path. Its numbers are meaningless; it only shows that nothing crashes.

## Design decisions (Task 1)

| Item | Choice |
|---|---|
| Pruning unit / rule | per-output-row, `floor(s·d_in)` zeros per row; ties broken by stable sort |
| Calibration | Wanda norms `‖X_:,j‖₂` and AWQ mean `|x|` use **all 128×512 tokens**. Layer-output errors and the AWQ/Q3 scale/bit searches use a fixed sample of 32 random token positions per sequence (4,096 tokens, seed 6304; positions saved) taken from the same 128 sequences. Errors are measured open-loop on activations of the unmodified FP16 model. |
| P3 sensitivity | OWL outlier ratio `D_ℓ` = fraction of Wanda scores > `M·mean`, per projection (196 units), `M∈{3,5,7}` |
| P3 allocation | `s_raw = s − λ(D−D̄)/(max D − min D + ε)`, `λ∈{0.05,0.10,0.15,0.20}`, `(M,λ)` selected **only** by dev-set (32×512 C4-train) NLL; then a bisected shift + whole-row increments + `extra` rows make the total zero count **exactly** equal the P1/P2 count (asserted); every `s_ℓ∈[0.10,0.85]`. All grid points are logged, including losers. |
| Quantizer (Q1/Q2/Q3) | asymmetric, group 128 along input columns, `s=max((max−min)/(2^b−1),2⁻²⁴)` in FP16 (the spec's 1e-8 floor underflows to 0 in FP16, so it is raised to the smallest FP16 subnormal), `z=clip(round(−min/s))`, round-half-even, zero padding if `d_in%128≠0`, dequantized FP16 weights evaluated densely |
| Packed bytes | per (row, group): `ceil(128·b/8)` payload + 2 B scale + 2 B zero-point (byte-aligned); + 2 B × 1536 compensating scales per `o_proj` (Q2/Q3) + all excluded parameters in FP16, tied embedding/head counted once. A real bit-packing round trip (`artifacts/pack_roundtrip.json`) checks the formula. |
| Sparse bytes | per matrix `ceil(out·in/8)` mask bytes + 2 B per nonzero; dense FP16 shown alongside (note: at low sparsity the sparse format is *larger* than dense) |
| AWQ implementation | **Reproduces:** activation-magnitude-based per-input-channel scales `s=s_x^α/√(max·min)` with a grid search over α∈{0,.25,.5,.75,1} minimising projection output MSE on calibration activations, weight rescaling before quantization, algebraic inverse-scale folding (q/k/v scale → `input_layernorm`, gate/up scale → `post_attention_layernorm`, down scale → `up_proj` rows, shared scale per q/k/v and per gate/up group). **Does not reproduce:** weight clipping search, block-level (layer-output) objective with FP16 pipeline propagation, sequential search through already-quantized layers, optimized INT4 inference kernels (TinyChat). `o_proj` keeps an explicit FP16 channel scale (GQA prevents folding into `v_proj`) and its bytes are counted. α=0 equals Q1, so searched calibration error ≤ Q1 error. |
| Q3 sensitivity / allocation | per-projection AWQ calibration output error `ΔE_ℓ(b)` for b∈{2,3,4,8} (same search + quantizer as Q2; scale-sharing members probed at equal bits, re-searched with their actual bits when building the model); greedy marginal-error-reduction-per-byte knapsack from all-2-bit under the Q2-INT4 / Q2-INT3 packed-byte budgets (any higher width considered, not only the next one) |
| HellaSwag | lm-evaluation-harness v1.0 formatting (`activity_label: ctx_a ctx_b.capitalize()`, bracket/`[title]` cleanup, `" "+ending`), zero-shot, `acc` = argmax Σlogp, `acc_norm` = argmax Σlogp / **character** length of the ending |
| Perplexity | supplied windows, each independent, first token context only, `N` = 50,000 (WikiText-2) and 50,000 (C4-val) scored tokens, FP32 log-softmax |
| Timing | 2 warm-ups + 5 synchronized repetitions; prefill 512 / 2048 tokens (batch 1, KV cache on, last-position logits), 64-token greedy decode from a 512-token prompt (prefill excluded from decode timer); peak `max_memory_allocated` incl. resident weights; **all dense FP16 execution** – AWQ conditions include the extra `o_proj` multiply |

Known limitations to state in the report: sensitivities are computed in isolation (no cross-layer interaction); calibration errors are open-loop; AWQ is a simplified re-implementation; `compress_seconds` of the first AWQ condition includes the (memoised) scale searches, and the Q2-INT4 time also includes the one-off full-precision equivalence check (`artifacts/awq_equivalence_check.json`).

## Where the evidence lives

`python task1/plot_task1.py` writes to `results/task1/{figures,tables}/{mandatory,appendix}/`.

**Mandatory (assignment "Required Evidence")**

| Requirement | Output |
|---|---|
| Two perplexity suites + HellaSwag, compact summary with paired changes from FP16 | `tables/mandatory/M1_main_summary` |
| Matched-budget checks | `M2_matched_budget_checks` |
| Paired 95% bootstrap CIs for P3−P2 and Q3−Q2 | `M3_paired_bootstrap_P3-P2_Q3-Q2` (raw: `bootstrap_results.json`) |
| Sensitivity visualization per adaptive method + final sparsity/bit maps | `figures/mandatory/M4_p3_sensitivity_and_sparsity_map`, `M5_q3_sensitivity_and_bit_map` |
| Calibration error vs held-out quality (+ dev-criterion transfer) | `M6_calibration_error_vs_heldout` (+ Spearman table), `M7_dev_criterion_transfer` |
| Resource accounting (sparsity, packed bytes, representation, compress time, peak memory, latency, theoretical vs measured) | `M8_resource_accounting`, `M9_calibration_and_selection_cost` |
| Qualitative HellaSwag cases | `M10_qualitative_hellaswag.md` |

**Appendix (recorded per the task text, not in Required Evidence)** – `figures/appendix`, `tables/appendix`: A1 quality vs sparsity (P1/P2/P3/2:4), A2 quality vs packed MB (FP16/Q1/Q2/Q3), A3 full P3 dev tuning grid, A4 Wanda score statistics & mask overlap (RQ1), A5 per-projection layer-output error, A6 Q3 allocation summary, A7 2:4 vs unstructured, A8 HellaSwag-512 diagnostic for all conditions, A9 P3-vs-P2 prediction flips, A10 reproducibility artifacts (parameter report, pack round-trip, AWQ equivalence check, selected IDs). INT8, 25%/75% pruning and 2:4 rows are in the summary tables. Promote A1/A2 to the main text if you want the quality-vs-budget plots there.

Saved for reproducibility: `task1_env.json` (checkpoint revision, tokenizer, versions, device, dtype, attention backend), `artifacts/manifest_ids.json` (calibration/dev/window/HellaSwag IDs, sampling seed), per-window NLLs and per-example HellaSwag scores in `conditions/*.json`.

## Attribution

Algorithms follow Sun et al. 2024 (Wanda), Lin et al. 2024 (AWQ), Yin et al. 2024 (OWL), Dong et al. 2020 (sensitivity-guided mixed precision) as cited in the assignment; all code here was written for this assignment (no reference implementations copied). Data/manifests come from the course repository `atml-pa4-datasets`.
