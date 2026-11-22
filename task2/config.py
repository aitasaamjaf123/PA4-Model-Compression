"""Task 2 shared configuration: paths, seeds, run-mode settings, byte-accounting formulas, env logging."""
from __future__ import annotations
import hashlib, json, os, platform, random, subprocess, sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np

TASK2_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK2_DIR.parent
DEFAULT_DATA_DIR = REPO_ROOT.parent / "atml-pa4-datasets"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "task2"

REF_SEED = 6304
MQAR_SEEDS = (6304, 6305, 6306)
QWEN_INSTRUCT = "Qwen/Qwen2.5-1.5B-Instruct"

# ---- dataset-repository file names / keys (verified against atml-pa4-datasets @ 6a0a9ec) ----
MQAR_TEST_FILE = "data/mqar/mqar_test.jsonl.gz"          # keys: id,split,regime,K,tokens,query_positions,answer_ids,source_positions,distances
MQAR_DEV_FILE = "data/mqar/mqar_development.jsonl.gz"
KV_FILE = "data/kv_retrieval/kv_retrieval_cases.jsonl.gz"  # keys: id,user_text,code,position,distractors,target_tokens,evidence_char_start,evidence_char_end
MQAR_GENERATOR_DIR = "scripts"                            # contains mqar_generator.py (make_example, validate)
QUESTION_MARKER = "QUESTION_BEGIN"                        # splits pre-question context from the question suffix inside user_text

# ---- MQAR model constants ----
MQAR_T, MQAR_VOCAB, MQAR_D, MQAR_H, MQAR_FF, MQAR_LAYERS = 256, 256, 128, 4, 512, 2
DIST_BINS = ((0, 32), (32, 64), (64, 128), (128, 256))
TRAIN_CFG = dict(peak_lr=8e-4, weight_decay=0.01, batch=32, updates=4500, warmup=200, final_lr_frac=0.15, clip=1.0)

# B3 presets. Byte arithmetic (fp32, per layer, H=4, dh=32):
#   B2 linear state      = H*(dh*dh+dh)*4                 = 16,896 B
#   B3 state             = H*(d_phi*dh+d_phi)*4 + H*W_local*dh*2*4
#   (W_local=32,d_phi=24) = 12,672 + 32,768 = 45,440 B  > 16,896 B  -> cannot match the LINEAR comparator
#   (W_local=8, d_phi=16) =  8,448 +  8,192 = 16,640 B <= 16,896 B  -> default
#   'window64' preset keeps (32,24) but matches against the W=64 sliding-window KV buffer (65,536 B).
B3_PRESETS = {"linear": dict(w_local=8, d_phi=16), "window64": dict(w_local=32, d_phi=24)}

# ---- KV-cache constants ----
GROUP = 64
SINK, RECENT = 8, 64
POLICIES = ("fp16", "sink_recent", "question_aware", "tokenwise_int4", "kivi_int4", "hybrid")
POLICY_LABELS = {"fp16": "Full FP16", "sink_recent": "Sink+Recent (FP16)", "question_aware": "Question-Aware (FP16)",
                 "tokenwise_int4": "Token-wise INT4", "kivi_int4": "KIVI-style INT4 (chan-K/tok-V)", "hybrid": "Hybrid FP16+INT2"}


@dataclass
class ModeCfg:
    name: str
    a_lengths: tuple
    a_reps: int
    a_warmup: int
    b_updates: int
    b_ckpts: tuple
    b_seeds: tuple
    b_pool: int
    b_smoke_runs: tuple      # None => all required runs
    b_sweep_T: tuple
    b_sweep_reps: int
    c_prompts: int           # None => all 180
    c_boot: int
    c_bench_reps: int
    c_bench_B: tuple
    c_bench_L: tuple
    c_max_new: int
    c_validate_n: int
    c_recon_layers_prompts: int


FULL = ModeCfg("full", (256, 512, 1024, 2048, 4096, 8192), 10, 3, 4500, (500, 1000, 1500, 2000, 3000, 4500), MQAR_SEEDS, 4500 * 32, None,
               (256, 1024, 4096, 8192), 10, None, 2000, 10, (1, 8), (2048, 4096), 10, 12, 180)
SMOKE = ModeCfg("smoke", (256, 512, 1024), 2, 1, 50, (10, 25, 50), (6304,), 2048,
                (("dense_mixed", 4), ("window_near", 4), ("linear_mixed", 4), ("dilated_mixed", 4), ("b3_mixed", 16)),
                (256, 1024), 2, 6, 2000, 2, (1, 8), (2048, 4096), 10, 3, 6)


def get_mode(name: str) -> ModeCfg:
    return {"full": FULL, "smoke": SMOKE}[name]


class Paths:
    def __init__(self, data_dir, results_dir):
        self.data_dir = Path(data_dir).resolve()
        self.root = Path(results_dir).resolve()
        self.main, self.appendix = self.root / "main_report", self.root / "appendix"
        self.part_a, self.part_b, self.part_c = self.root / "part_a", self.root / "part_b", self.root / "part_c"
        self.runs_b = self.part_b / "runs"
        self.ckpt_b = self.part_b / "checkpoints"
        self.cache = REPO_ROOT / ".cache" / "task2"
        for p in (self.main, self.appendix, self.part_a, self.part_b, self.part_c, self.runs_b, self.ckpt_b, self.cache):
            p.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if hasattr(o, "item"): return o.item()
    return str(o)


def sha256_file(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


# ---- KV byte accounting (shared by Part C and the plots) ----
@dataclass
class KVGeom:
    n_layers: int
    n_kv_heads: int
    head_dim: int

    @property
    def chan(self) -> int:               # n_l * H_kv * d_h  (7168 for Qwen2.5-1.5B)
        return self.n_layers * self.n_kv_heads * self.head_dim

    @property
    def fp16_token_bytes(self) -> int:   # K+V bytes of one FP16 token across all layers
        return 4 * self.chan


def m16(g: KVGeom, L: int) -> int:
    return 4 * g.chan * L


def mb(g: KVGeom, L: int, bits: int, G: int = GROUP) -> int:
    """Assignment formula M_b(L): complete 64-token groups packed (payload + 4 B FP16 scale/offset), trailing L mod 64 tokens FP16."""
    return 2 * g.chan * ((L // G) * (G * bits // 8 + 4) + 2 * (L % G))


def collect_env(paths: Paths, extra: dict | None = None) -> dict:
    import torch
    info = dict(python=sys.version.split()[0], platform=platform.platform(), torch=torch.__version__, cuda=torch.version.cuda,
                cuda_available=torch.cuda.is_available(), reference_seed=REF_SEED, mqar_seeds=list(MQAR_SEEDS),
                checkpoint=QWEN_INSTRUCT, dtype="float16")
    try:
        import transformers, huggingface_hub
        info.update(transformers=transformers.__version__, huggingface_hub=huggingface_hub.__version__)
    except Exception as e:  # pragma: no cover
        info["transformers_error"] = str(e)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(cuda_device=p.name, cuda_capability=f"{p.major}.{p.minor}", cuda_total_mem_MB=p.total_memory // 2**20)
    try:
        info["data_repo_commit"] = subprocess.run(["git", "-C", str(paths.data_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        info["data_repo_commit"] = None
    info["data_file_sha256"] = {n: sha256_file(paths.data_dir / n) for n in (MQAR_TEST_FILE, MQAR_DEV_FILE, KV_FILE) if (paths.data_dir / n).exists()}
    if extra:
        info.update(extra)
    path = paths.root / "task2_env.json"
    old = load_json(path) if path.exists() else {}
    old.update(info)
    save_json(old, path)
    return old


def update_env(paths: Paths, **kw):
    path = paths.root / "task2_env.json"
    old = load_json(path) if path.exists() else {}
    old.update(kw)
    save_json(old, path)
