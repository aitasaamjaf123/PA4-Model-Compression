"""Prints context + endings of the fixed qualitative HellaSwag cases (for the report text). Run on Kaggle / anywhere the data repo exists:
    python task1/dump_hellaswag_cases.py --data_dir ../atml-pa4-datasets --results_dir results/task1"""
import argparse, gzip, json
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--data_dir", default="../atml-pa4-datasets"); ap.add_argument("--results_dir", default="results/task1"); a = ap.parse_args()
orders = json.load(open(Path(a.results_dir) / "artifacts/qualitative_hellaswag_indices.json"))["orders"]
with gzip.open(Path(a.data_dir) / "data/public_locked/hellaswag_val_locked.jsonl.gz", "rt", encoding="utf-8") as f: rows = {r["order"]: r for r in map(json.loads, f)}
for o in orders:
    ex = rows[o]["example"]; print(f"\n=== order {o} | gold = {'ABCD'[int(ex['label'])]} ===\n{ex['activity_label']}: {ex['ctx_a']} {ex['ctx_b']}")
    for k, e in enumerate(ex["endings"]): print(f"  {'ABCD'[k]}. {e}")
