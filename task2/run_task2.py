"""Task 2 entry point.  python task2/run_task2.py --mode smoke|full --part all|A|B|C [--data_dir ../atml-pa4-datasets] [--force]"""
from __future__ import annotations
import argparse, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, REF_SEED, Paths, get_mode, set_seed, collect_env, update_env


DATA_URL = "https://github.com/AbDu11aHHH/atml-pa4-datasets.git"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--part", choices=["all", "A", "B", "C"], default="all")
    ap.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--results_dir", default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--b3_preset", choices=["linear", "window64"], default="linear", help="B3 state-byte comparator (see config.B3_PRESETS)")
    ap.add_argument("--force", action="store_true", help="recompute cached Part B runs / Part C per-prompt records")
    ap.add_argument("--no_plots", action="store_true")
    args = ap.parse_args()

    import torch
    assert torch.cuda.is_available(), "CUDA GPU required"
    cfg = get_mode(args.mode)
    paths = Paths(args.data_dir, args.results_dir)
    if not (paths.data_dir / "data").exists():  # auto-fetch the course data repo on the machine running this (Kaggle needs Internet ON)
        import subprocess
        print(f"dataset repo not found at {paths.data_dir}; cloning {DATA_URL}")
        subprocess.run(["git", "clone", DATA_URL, str(paths.data_dir)], check=True)
    assert (paths.data_dir / "data").exists(), f"dataset repo not found at {paths.data_dir}; pass --data_dir"
    set_seed(REF_SEED)
    collect_env(paths, dict(mode=args.mode, b3_preset=args.b3_preset))
    t0, timings = time.time(), {}
    parts = ["A", "B", "C"] if args.part == "all" else [args.part]
    for part in parts:
        s = time.time()
        print(f"\n===== Part {part} ({args.mode}) =====")
        if part == "A":
            from part_a_attention import run_part_a
            run_part_a(cfg, paths)
        elif part == "B":
            from part_b_mqar import run_part_b
            run_part_b(cfg, paths, b3_preset=args.b3_preset, force=args.force)
        else:
            from part_c_kvcache import run_part_c
            run_part_c(cfg, paths, force=args.force)
        timings[part] = time.time() - s
        update_env(paths, **{f"wallclock_s_part_{part}": timings[part]})
        torch.cuda.empty_cache()
    if not args.no_plots:
        try:
            import plot_task2
            plot_task2.make_all(paths, cfg)
        except Exception:
            traceback.print_exc()
            print("plotting failed; re-run: python task2/plot_task2.py")
    print(f"\nDone in {time.time() - t0:.0f}s: {timings}. Outputs: {paths.root}")


if __name__ == "__main__":
    main()
