"""ONE FILE TO RUN ON KAGGLE.

    !python /kaggle/working/atml-pa4/kaggle_task1.py --mode smoke   # ~10-20 min: tiny end-to-end check of every code path (results/task1_smoke)
    !python /kaggle/working/atml-pa4/kaggle_task1.py --mode full    # the real experiment (results/task1)

Both modes: clone the course data repo next to this repo (if missing) -> pin transformers/huggingface_hub -> setup_data.py --public (if needed)
-> run task1/run_task1.py -> task1/plot_task1.py. Re-running resumes: finished conditions are skipped (add --force to recompute).
Needs Internet ON + GPU (T4 / P100) in the Kaggle notebook settings.
"""
import argparse, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
DATA_URL = "https://github.com/AbDu11aHHH/atml-pa4-datasets.git"


def sh(cmd, cwd=None):
    print(f"\n$ {cmd}", flush=True); r = subprocess.run(cmd, shell=True, cwd=cwd)
    if r.returncode != 0: sys.exit(f"command failed ({r.returncode}): {cmd}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], required=True)
    ap.add_argument("--data_dir", default=str(REPO.parent / "atml-pa4-datasets"))
    ap.add_argument("--model_id", default="Qwen/Qwen2.5-1.5B", help="e.g. Qwen/Qwen2.5-0.5B for an even faster smoke test")
    ap.add_argument("--force", action="store_true"); ap.add_argument("--only", default=""); ap.add_argument("--skip_timing", action="store_true")
    ap.add_argument("--skip_setup", action="store_true", help="skip pip / data preparation")
    a = ap.parse_args(); data = Path(a.data_dir)
    if not a.skip_setup:
        if not (data / ".git").exists(): sh(f"git clone {DATA_URL} {data}")
        sh('python -m pip install -q "transformers==4.57.1" "huggingface_hub==0.36.2" "datasets>=3,<5" pandas matplotlib')
        need = ["c4_calibration", "c4_development", "c4_validation_windows", "wikitext2_test_windows", "hellaswag_val"]
        if not all((data / "data/public_locked" / f"{n}_locked.jsonl.gz").exists() for n in need): sh("python scripts/setup_data.py --public", cwd=data)
        sh("python scripts/check_setup.py", cwd=data)
    sh("python tests/test_pure_utils.py", cwd=REPO)
    cmd = f"python task1/run_task1.py --data_dir {data} --model_id {a.model_id}" + (" --smoke" if a.mode == "smoke" else "") + (" --force" if a.force else "") + (f" --only {a.only}" if a.only else "") + (" --skip_timing" if a.skip_timing else "")
    sh(cmd, cwd=REPO)
    res = "results/task1_smoke" if a.mode == "smoke" else "results/task1"
    sh(f"python task1/plot_task1.py --results_dir {res}", cwd=REPO)
    print(f"\nDONE. Outputs in {REPO / res}  (summary.csv, bootstrap_results.json, tables/, figures/). Zip with:  cd {REPO} && zip -r task1_results.zip {res}", flush=True)


if __name__ == "__main__":
    main()
