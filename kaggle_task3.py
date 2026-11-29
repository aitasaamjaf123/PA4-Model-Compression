"""Kaggle launcher for Task 3 (mirrors kaggle_task2.py).

Notebook usage:
    !git clone https://github.com/aitasaamjaf123/PA4-Model-Compression.git /kaggle/working/atml-pa4
    !python /kaggle/working/atml-pa4/kaggle_task3.py --mode smoke
    !python /kaggle/working/atml-pa4/kaggle_task3.py --mode full
Optional: --step all|1..7|plots, --skip_setup (data/libs already prepared). Extra args are not needed.
Needs: Internet ON, GPU ON. torch/CUDA are never touched (Kaggle's build is used).
"""
import argparse, os, shutil, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
WORK = Path(os.environ.get('WORK', REPO.parent))
DATA_DIR = WORK / 'atml-pa4-datasets'
DATA_URL = 'https://github.com/AbDu11aHHH/atml-pa4-datasets.git'


def run(cmd, cwd=None):
    print('$', ' '.join(map(str, cmd)), flush=True); subprocess.run(list(map(str, cmd)), cwd=cwd, check=True)


def setup():
    if not (DATA_DIR / '.git').exists(): run(['git', 'clone', DATA_URL, DATA_DIR])
    run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.1', 'huggingface_hub==0.36.2', 'datasets>=3,<5', 'scipy', 'pandas', 'matplotlib', 'accelerate', 'safetensors'])
    import importlib; [importlib.invalidate_caches()]
    chk = 'import torch,transformers,huggingface_hub as h;print("torch",torch.__version__,"cuda",torch.cuda.is_available(),"tf",transformers.__version__,"hub",h.__version__);assert torch.cuda.is_available(),"GPU is OFF";assert transformers.__version__=="4.57.1" and h.__version__=="0.36.2"'
    run([sys.executable, '-c', chk])
    pub = DATA_DIR / 'data/public_locked/gsm8k_train_locked.jsonl.gz'
    if not pub.exists(): run([sys.executable, 'scripts/setup_data.py', '--public'], cwd=DATA_DIR)
    if not (DATA_DIR / 'data/prefix_banks/prefix_banks_locked.jsonl.gz').exists(): run([sys.executable, 'scripts/setup_data.py', '--prefix-banks'], cwd=DATA_DIR)
    run([sys.executable, 'scripts/check_setup.py'], cwd=DATA_DIR) if (DATA_DIR / 'scripts/check_setup.py').exists() else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', choices=['smoke', 'full'], required=True)
    ap.add_argument('--step', default='all'); ap.add_argument('--skip_setup', action='store_true'); a = ap.parse_args()
    if not a.skip_setup: setup()
    out = f'results/task3{"_smoke" if a.mode == "smoke" else ""}'
    run([sys.executable, '-m', 'task3.run_task3', '--mode', a.mode, '--step', a.step, '--data_dir', DATA_DIR], cwd=REPO)
    z = shutil.make_archive(str(WORK / f'task3_results_{a.mode}'), 'zip', REPO / out)
    print(f'\nDone. Results: {REPO / out}\nDownloadable zip: {z}')


if __name__ == '__main__':
    main()
