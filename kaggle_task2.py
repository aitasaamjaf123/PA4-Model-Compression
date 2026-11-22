"""ONE FILE TO RUN TASK 2 ON KAGGLE (place at the repo root next to kaggle_task1.py).

    !python /kaggle/working/atml-pa4/kaggle_task2.py --mode smoke   # minutes: tiny end-to-end check of Parts A/B/C (results/task2_smoke)
    !python /kaggle/working/atml-pa4/kaggle_task2.py --mode full    # the real experiment, several hours (results/task2)

Clones the course data repo next to this repo (if missing) -> pins transformers/huggingface_hub -> task2/run_task2.py -> task2/plot_task2.py -> zips results.
Re-running resumes: finished Part B runs and Part C prompts are skipped (add --force to recompute). Needs Internet ON + GPU in the Kaggle notebook settings.
"""
import argparse, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
DATA_URL = "https://github.com/AbDu11aHHH/atml-pa4-datasets.git"


def sh(cmd, cwd=None):
    print(f"\n$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd)
    if r.returncode != 0:
        sys.exit(f"command failed ({r.returncode}): {cmd}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], required=True)
    ap.add_argument("--part", choices=["all", "A", "B", "C"], default="all")
    ap.add_argument("--data_dir", default=str(REPO.parent / "atml-pa4-datasets"))
    ap.add_argument("--b3_preset", choices=["linear", "window64"], default="linear")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip_setup", action="store_true", help="skip git clone / pip")
    a = ap.parse_args()
    data = Path(a.data_dir)
    res = "results/task2_smoke" if a.mode == "smoke" else "results/task2"
    if not a.skip_setup:
        if not (data / ".git").exists():
            sh(f"git clone {DATA_URL} {data}")
        sh('python -m pip install -q "transformers==4.57.1" "huggingface_hub==0.36.2" pandas matplotlib')
    sh("python -c \"import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.get_device_name(0))\"")
    cmd = f"python task2/run_task2.py --mode {a.mode} --part {a.part} --data_dir {data} --results_dir {res} --b3_preset {a.b3_preset}" + (" --force" if a.force else "")
    sh(cmd, cwd=REPO)
    sh(f"zip -qr {REPO.parent}/task2_{a.mode}_results.zip {res} -x '{res}/part_b/checkpoints/*'", cwd=REPO)
    print(f"\nDONE. Outputs in {REPO / res} (main_report/, appendix/, task2_env.json). Zip: {REPO.parent}/task2_{a.mode}_results.zip", flush=True)


if __name__ == "__main__":
    main()
