"""Task 1 constants and run configuration. Every manifest path / key used by the code is defined here so it can be verified in one place."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path

SEED = 6304
MODEL_ID = "Qwen/Qwen2.5-1.5B"
DTYPE_NAME = "float16"

# ---- eligible projections --------------------------------------------------------------------------------------------
PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_PROJS = ("gate_proj", "up_proj", "down_proj")
# calibration-input key for every projection (q/k/v share an input, gate/up share an input)
INPUT_KEY = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in", "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_in"}
# AWQ scale-sharing groups: (group name, members, calibration-input key, where the inverse scale is folded)
AWQ_GROUPS = (("qkv", ("q_proj", "k_proj", "v_proj"), "attn_in"), ("o", ("o_proj",), "o_in"), ("gateup", ("gate_proj", "up_proj"), "mlp_in"), ("down", ("down_proj",), "down_in"))

# ---- dataset manifests (produced by `scripts/setup_data.py --public` inside the course data repo) --------------------
PUBLIC_LOCKED_DIR = "data/public_locked"
FILE_CALIB = "c4_calibration_locked.jsonl.gz"        # keys: source_row, token_offset, token_ids (512)
FILE_DEV = "c4_development_locked.jsonl.gz"          # same keys
FILE_WIKI = "wikitext2_test_windows_locked.jsonl.gz"  # keys: source_row, token_offset, token_ids, score_target_offsets=[1,n+1], scored_tokens
FILE_C4VAL = "c4_validation_windows_locked.jsonl.gz"  # same keys
FILE_HS = "hellaswag_val_locked.jsonl.gz"            # keys: order, source_row_index, example{activity_label, ctx_a, ctx_b, ctx, endings, label}
REVISIONS_FILE = "data/local_source_revisions.json"  # {"revisions": {"model_base": <sha>, ...}}
REVISION_KEY = "model_base"

# ---- compression hyper-parameters ------------------------------------------------------------------------------------
GROUP_SIZE = 128
SPARSITIES = (0.25, 0.50, 0.75)
P3_SPARSITIES = (0.50, 0.75)
P3_M_GRID = (3, 5, 7)
P3_LAMBDA_GRID = (0.05, 0.10, 0.15, 0.20)
S_MIN, S_MAX = 0.10, 0.85
QUANT_BITS = (8, 4, 3)
Q3_BITS = (2, 3, 4, 8)
AWQ_ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
HS_DIAG_N = 512
HS_QUALITATIVE_N = 5
BOOTSTRAP_RESAMPLES = 2000
FP16_MAX = 65504.0

# ---- conditions: name -> (family, parameter, hellaswag subset) ---------------------------------------------------------
def _cond():
    c = [("fp16", "baseline", None, "full")]
    for s in SPARSITIES: c.append((f"p1_{int(s*100)}", "p1", s, "full" if s == 0.5 else "diag"))
    for s in SPARSITIES: c.append((f"p2_{int(s*100)}", "p2", s, "full" if s == 0.5 else "diag"))
    for s in P3_SPARSITIES: c.append((f"p3_{int(s*100)}", "p3", s, "full" if s == 0.5 else "diag"))
    c.append(("s24_50", "s24", 0.5, "diag"))
    for b in QUANT_BITS: c.append((f"q1_int{b}", "q1", b, "diag" if b == 8 else "full"))
    for b in QUANT_BITS: c.append((f"q2_int{b}", "q2", b, "diag" if b == 8 else "full"))
    for b in (4, 3): c.append((f"q3_int{b}budget", "q3", b, "full"))
    return c

CONDITIONS = _cond()


@dataclass
class Task1Config:
    data_dir: str = "../atml-pa4-datasets"
    results_dir: str = "results/task1"
    model_id: str = MODEL_ID
    seed: int = SEED
    device: str = "cuda"
    smoke: bool = False
    force: bool = False
    only: list = field(default_factory=list)
    skip_timing: bool = False
    ppl_batch: int = 8
    hs_batch: int = 4
    cal_tokens_per_seq: int = 32
    n_calib: int = 128
    n_dev: int = 32
    ppl_max_windows: int = 0          # 0 = all supplied windows
    hs_n: int = 2000
    hs_diag_n: int = HS_DIAG_N
    p3_m_grid: tuple = P3_M_GRID
    p3_lambda_grid: tuple = P3_LAMBDA_GRID
    prefill_lens: tuple = (512, 2048)
    decode_prompt: int = 512
    decode_new: int = 64
    timing_reps: int = 5
    timing_warmup: int = 2

    def apply_smoke(self):
        """Tiny run that exercises every code path (all conditions) in a few minutes. NOT for reporting."""
        self.smoke = True
        self.results_dir = self.results_dir.rstrip("/") + "_smoke"
        self.n_calib, self.n_dev = 8, 4
        self.ppl_max_windows = 4
        self.hs_n, self.hs_diag_n = 16, 8
        self.p3_m_grid, self.p3_lambda_grid = (5,), (0.10, 0.20)
        self.prefill_lens, self.decode_prompt, self.decode_new = (128, 256), 128, 8
        self.timing_reps, self.timing_warmup = 2, 1
        self.cal_tokens_per_seq = 16
        return self

    def resolve(self, repo_root: Path):
        d = Path(self.data_dir)
        self.data_path = d if d.is_absolute() else (repo_root / d).resolve()
        r = Path(self.results_dir)
        self.results_path = r if r.is_absolute() else (repo_root / r).resolve()
        self.results_path.mkdir(parents=True, exist_ok=True)
        return self

    def to_dict(self):
        d = asdict(self)
        return d
