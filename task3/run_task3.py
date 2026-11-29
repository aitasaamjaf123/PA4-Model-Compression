"""Single entry point for Task 3.

  python -m task3.run_task3 --mode smoke            # ~3-5 min end-to-end sanity run (1 seed, tiny quotas, 8 prompts)
  python -m task3.run_task3 --mode full             # full specification (2 seeds, 40k scored tokens each, 120 prompts)
  python -m task3.run_task3 --mode full --step 6    # resume / run a single step (1..7) or --step plots

Steps: 1 sampler gates | 2 baseline | 3 off-policy distillation | 4 on-policy distillation | 5 prefix alignment | 6 speculative benchmark | 7 workload/cost analysis
Finished distillation runs (checkpoints/<dir>/<method>_<seed>/cost.json + merged/) are reused; delete a run folder to retrain it.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from task3.config import Cfg, build_prompt_ids, cfg_to_dict, check_train_test_disjoint, get_cfg, get_eos_ids, load_test_prompts, write_json, REVISIONS_REL, TEACHER_NAME, STUDENT_NAME
from task3.sampler import run_gate1a, run_gate1b


def tokenizer_gate(cfg: Cfg):
    """Teacher and student must agree on token ids, EOS ids, vocab and the non-thinking chat-template text for a fixed prompt set."""
    from transformers import AutoTokenizer
    t, s = AutoTokenizer.from_pretrained(TEACHER_NAME), AutoTokenizer.from_pretrained(STUDENT_NAME)
    prompts = ['Example 123', 'Hello there', 'A complicated example with 𝜋', 'What is 17 * 23?'] + [p['text'] for p in load_test_prompts(cfg)[:6]]
    for x in prompts:
        assert t.encode(x) == s.encode(x), f'token ids differ for {x!r}'
        msg = [{'role': 'user', 'content': x}]
        a = t.apply_chat_template(msg, tokenize=False, add_generation_prompt=True); b = s.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        assert a == b, 'chat-template text differs'; assert build_prompt_ids(t, x) == build_prompt_ids(s, x)
    assert get_eos_ids(t) == get_eos_ids(s) and t.eos_token_id == s.eos_token_id and t.pad_token_id == s.pad_token_id and len(t) == len(s) and t.get_vocab() == s.get_vocab()
    assert '<think>' not in a, 'non-thinking template expected'
    return dict(passed=True, n_prompts=len(prompts), eos_ids=get_eos_ids(t), vocab_size=len(t), tokenizer_class=type(t).__name__, chat_template_example=a)


def write_env(cfg: Cfg):
    import torch, transformers, huggingface_hub
    env = dict(mode=cfg.mode, torch=torch.__version__, transformers=transformers.__version__, huggingface_hub=huggingface_hub.__version__, cuda=torch.version.cuda, dtype='float16 (frozen backbones) / float32 (LoRA adapters)',
               device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', cfg=cfg_to_dict(cfg))
    from task3.distillation import load_lm
    for tag, name in (('teacher', TEACHER_NAME), ('student', STUDENT_NAME)):
        m = load_lm(name, cfg.device)
        env[tag] = dict(name=name, revision_hash=getattr(m.config, '_commit_hash', None), attn_backend=m.config._attn_implementation, vocab_size=m.config.vocab_size, n_params=sum(p.numel() for p in m.parameters()),
                        generation_config_defaults={k: v for k, v in m.generation_config.to_dict().items() if k in ('repetition_penalty', 'temperature', 'top_p', 'top_k', 'do_sample', 'eos_token_id')})
        del m
    env['tokenizer'] = tokenizer_gate(cfg)
    rv = cfg.data / REVISIONS_REL
    env['dataset_revisions'] = json.load(open(rv)) if rv.exists() else 'data/local_source_revisions.json not found (run setup_data.py --public)'
    env['train_test_audit'] = check_train_test_disjoint(cfg)
    write_json(cfg.out_dir / 'task3_env.json', env); print('[env] wrote task3_env.json'); torch_empty()
    return env


def torch_empty():
    import torch; torch.cuda.empty_cache()


def step1(cfg: Cfg):
    import torch
    from task3.distillation import load_lm, load_tok
    out = dict(tokenizer=tokenizer_gate(cfg)); t0 = time.time(); g1a = run_gate1a(cfg.markov_trials); out['gate1a'] = g1a; out['gate1a_seconds'] = time.time() - t0
    tok = load_tok(); eos = get_eos_ids(tok); target, draft = load_lm(TEACHER_NAME, cfg.device), load_lm(STUDENT_NAME, cfg.device)
    out['gate1b'] = run_gate1b(target, draft, tok, eos, lambda s: build_prompt_ids(tok, s), cfg.device); del target, draft; torch_empty()
    keys = g1a['exact_g2']['keys']; j = pd.DataFrame(dict(sequence=keys, target_prob=g1a['exact_g2']['target_prob']))
    for k in ('exact_g2', 'exact_g3', 'broken_g2', 'broken_g3'): j[f'{k}_empirical'] = g1a[k]['empirical_prob']; j[f'{k}_count'] = g1a[k]['counts']
    j.to_csv(cfg.raw / 'markov_joint.csv', index=False); write_json(cfg.raw / 'sampler_validation.json', out)
    print('[step1] PASSED: ' + ', '.join(f'{k}: p={v["p_value"]:.3g}' for k, v in g1a.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['smoke', 'full'], required=True); ap.add_argument('--step', default='all', choices=['all', '1', '2', '3', '4', '5', '6', '7', 'plots'])
    ap.add_argument('--data_dir', default='../atml-pa4-datasets'); ap.add_argument('--out_dir', default=None); ap.add_argument('--ckpt_dir', default=None)
    ap.add_argument('--merge_atol', type=float, default=1e-2); a = ap.parse_args()
    cfg = get_cfg(a.mode, a.data_dir, a.out_dir or ('results/task3' if a.mode == 'full' else 'results/task3_smoke'), a.ckpt_dir or f'checkpoints/task3_{a.mode}'); cfg.merge_atol = a.merge_atol
    from task3 import benchmark_spec as B, distillation as D, prefix_eval as P, plot_task3 as PL
    steps = {'1': step1, '2': B.step2_baseline, '3': lambda c: D.run_distillation(c, 'off'), '4': lambda c: D.run_distillation(c, 'on'), '5': P.run_prefix_eval, '6': B.step6_main, '7': B.step7_analysis}
    todo = list(steps) if a.step == 'all' else ([] if a.step == 'plots' else [a.step]); times = {}; T0 = time.time()
    if a.step in ('all', '1'): write_env(cfg)
    for s in todo:
        t = time.time(); print(f'\n===== Step {s} ({cfg.mode}) ====='); steps[s](cfg); times[s] = time.time() - t; write_json(cfg.raw / f'step_times_{a.step}.json', times)
    if a.step in ('all', 'plots'): print('\n===== Plots / tables ====='); PL.main(str(cfg.out_dir))
    print(f'\nTotal {time.time() - T0:.1f}s. Outputs: {cfg.out_dir}/main_report and {cfg.out_dir}/appendix')


if __name__ == '__main__':
    main()
