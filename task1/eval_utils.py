"""Data loading, calibration-activation capture, perplexity, zero-shot HellaSwag scoring, and bootstrap re-exports."""
from __future__ import annotations
import gzip, json, re
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from config import PUBLIC_LOCKED_DIR, FILE_CALIB, FILE_DEV, FILE_WIKI, FILE_C4VAL, FILE_HS, REVISIONS_FILE, REVISION_KEY, INPUT_KEY
from pure_utils import bootstrap_ppl, bootstrap_acc  # noqa: F401  (re-exported)


def read_jsonl_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f: return [json.loads(l) for l in f if l.strip()]


def model_revision(data_path: Path):
    p = Path(data_path) / REVISIONS_FILE
    if p.exists(): return json.loads(p.read_text())["revisions"].get(REVISION_KEY)
    return None


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------
def load_task1_data(cfg):
    base = Path(cfg.data_path) / PUBLIC_LOCKED_DIR
    need = [FILE_CALIB, FILE_DEV, FILE_WIKI, FILE_C4VAL, FILE_HS]
    missing = [f for f in need if not (base / f).exists()]
    if missing: raise FileNotFoundError(f"Missing {missing} in {base}. Run `python scripts/setup_data.py --public` inside {cfg.data_path}.")
    calib, dev = read_jsonl_gz(base / FILE_CALIB), read_jsonl_gz(base / FILE_DEV)
    wiki, c4v, hs = read_jsonl_gz(base / FILE_WIKI), read_jsonl_gz(base / FILE_C4VAL), read_jsonl_gz(base / FILE_HS)
    assert len(calib) == 128 and len(dev) == 32 and len(hs) == 2000, (len(calib), len(dev), len(hs))
    assert all(len(x["token_ids"]) == 512 for x in calib + dev)
    for nm, w in (("wikitext2", wiki), ("c4_validation", c4v)):
        assert sum(x["scored_tokens"] for x in w) == 50000, nm
        assert all(x["score_target_offsets"] == [1, len(x["token_ids"])] and x["scored_tokens"] == len(x["token_ids"]) - 1 for x in w), f"{nm}: unexpected scoring-window layout"
    hs = sorted(hs, key=lambda x: x["order"])
    out = dict(calib=[x["token_ids"] for x in calib[: cfg.n_calib]], dev=[x["token_ids"] for x in dev[: cfg.n_dev]], hs_raw=hs[: cfg.hs_n])
    mw = cfg.ppl_max_windows or None
    out["wiki"] = [x["token_ids"] for x in wiki[:mw]]; out["c4val"] = [x["token_ids"] for x in c4v[:mw]]
    out["ids"] = dict(calib_source_rows=[x["source_row"] for x in calib[: cfg.n_calib]], dev_source_rows=[x["source_row"] for x in dev[: cfg.n_dev]], wiki_windows=[(x["source_row"], x["token_offset"], x["scored_tokens"]) for x in wiki[:mw]],
                      c4val_windows=[(x["source_row"], x["token_offset"], x["scored_tokens"]) for x in c4v[:mw]], hellaswag_orders=[x["order"] for x in hs[: cfg.hs_n]], hellaswag_source_rows=[x["source_row_index"] for x in hs[: cfg.hs_n]],
                      calibration_sample_seed=cfg.seed, cal_tokens_per_seq=cfg.cal_tokens_per_seq)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# calibration capture
# ---------------------------------------------------------------------------------------------------------------------
@torch.inference_mode()
def capture_calibration(model, seqs, device, tokens_per_seq=32, seed=6304, batch=8):
    """One FP16 pass over the calibration sequences. For each projection input (attn_in / o_in / mlp_in / down_in per layer) accumulate over ALL tokens
    the per-channel sum of squares (-> Wanda norms ||X_:,j||_2) and sum of |x| (-> AWQ mean activation magnitude), and keep a fixed random sample of
    `tokens_per_seq` token positions per sequence (same positions for every projection) for layer-output-error evaluation and AWQ scale search."""
    layers = model.model.layers; L = seqs[0].__len__(); assert all(len(s) == L for s in seqs)
    rng = np.random.default_rng(seed); pos = [np.sort(rng.choice(L, size=tokens_per_seq, replace=False)) for _ in seqs]
    mods = [dict(attn_in=blk.self_attn.q_proj, o_in=blk.self_attn.o_proj, mlp_in=blk.mlp.gate_proj, down_in=blk.mlp.down_proj) for blk in layers]
    acc = [{k: dict(sumsq=None, sumabs=None, n=0, X=[]) for k in m} for m in mods]
    cur = dict(idx=None); handles = []
    def make_hook(l, k):
        def hook(mod, args):
            x = args[0]; d = x.shape[-1]; xf = x.reshape(-1, d)
            a = acc[l][k]; xx = xf.float()
            a["sumsq"] = xx.pow(2).sum(0) if a["sumsq"] is None else a["sumsq"] + xx.pow(2).sum(0)
            a["sumabs"] = xx.abs().sum(0) if a["sumabs"] is None else a["sumabs"] + xx.abs().sum(0)
            a["n"] += xf.shape[0]; a["X"].append(xf[cur["idx"]].cpu())
        return hook
    for l, m in enumerate(mods):
        for k, mod in m.items(): handles.append(mod.register_forward_pre_hook(make_hook(l, k)))
    try:
        for i in range(0, len(seqs), batch):
            b = seqs[i:i + batch]; ids = torch.tensor(b, dtype=torch.long, device=device)
            cur["idx"] = torch.tensor(np.concatenate([j * L + pos[i + j] for j in range(len(b))]), dtype=torch.long, device=device)
            model.model(input_ids=ids, use_cache=False)
    finally:
        for h in handles: h.remove()
    stats = []
    for l in range(len(layers)):
        sl = {}
        for k, a in acc[l].items():
            sl[k] = dict(norm=a["sumsq"].sqrt().cpu(), mean_abs=(a["sumabs"] / a["n"]).cpu(), n_tokens=a["n"], X=torch.cat(a["X"]))
        stats.append(sl)
    return stats


# ---------------------------------------------------------------------------------------------------------------------
# perplexity
# ---------------------------------------------------------------------------------------------------------------------
@torch.inference_mode()
def eval_windows(model, windows, device, batch_size=8, pad_id=0):
    """Per-window summed NLL and scored-token count. Every window is an independent sequence (no state across windows); the first token is context only.
    lm_head is applied per sample on the unpadded span; log-probabilities are computed in FP32."""
    nll, cnt = [], []
    for i in range(0, len(windows), batch_size):
        b = windows[i:i + batch_size]; Lm = max(len(w) for w in b)
        ids = torch.full((len(b), Lm), pad_id, dtype=torch.long); mask = torch.zeros((len(b), Lm), dtype=torch.long)
        for j, w in enumerate(b): ids[j, :len(w)] = torch.tensor(w); mask[j, :len(w)] = 1
        ids, mask = ids.to(device), mask.to(device)
        h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        for j, w in enumerate(b):
            n = len(w) - 1; logits = model.lm_head(h[j, :n]).float()
            nll.append(float(F.cross_entropy(logits, ids[j, 1:n + 1], reduction="sum").item())); cnt.append(n)
    return np.array(nll), np.array(cnt)


def summarize_ppl(nll, cnt):
    N = int(cnt.sum()); mean = float(nll.sum() / N)
    return dict(N=N, mean_nll=mean, ppl=float(np.exp(min(mean, 700))), n_windows=int(len(cnt)))


def dev_nll(model, dev_seqs, device, batch_size=8, pad_id=0):
    nll, cnt = eval_windows(model, dev_seqs, device, batch_size, pad_id)
    return float(nll.sum() / cnt.sum())


# ---------------------------------------------------------------------------------------------------------------------
# HellaSwag (lm-evaluation-harness `hellaswag` task, version 1.0 conventions)
# ---------------------------------------------------------------------------------------------------------------------
def hs_preprocess(text):
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


HS_FORMAT = ("lm-eval hellaswag v1.0: query = preprocess(activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize()); choice = preprocess(ending); continuation = ' ' + choice; "
             "context/continuation split as in lm-eval (whole = enc(ctx+cont), cont = whole[len(enc(ctx)):]); zero-shot; acc = argmax sum logp; acc_norm = argmax sum logp / len(choice in characters)")


def prepare_hellaswag(hs_raw, tok):
    items = []
    for r in hs_raw:
        ex = r["example"]; q = hs_preprocess(ex["activity_label"] + ": " + ex["ctx_a"] + " " + ex["ctx_b"].capitalize()); choices = [hs_preprocess(e) for e in ex["endings"]]
        ctx_ids = tok(q, add_special_tokens=False)["input_ids"]; conts = []
        for c in choices:
            whole = tok(q + " " + c, add_special_tokens=False)["input_ids"]; conts.append(whole[len(ctx_ids):])
        items.append(dict(order=r["order"], context=q, endings=choices, ctx_ids=ctx_ids, cont_ids=conts, char_len=[float(len(c)) for c in choices], label=int(ex["label"])))
    return items


@torch.inference_mode()
def eval_hellaswag(model, items, device, batch_examples=4, pad_id=0):
    """Returns per-example dict(order, ll[4], pred, pred_norm, label, correct, correct_norm) and aggregate acc / acc_norm."""
    res = []
    for i in range(0, len(items), batch_examples):
        b = items[i:i + batch_examples]; seqs, meta = [], []
        for e, it in enumerate(b):
            for c in range(4): seqs.append(it["ctx_ids"] + it["cont_ids"][c]); meta.append((e, c, len(it["ctx_ids"]), len(seqs[-1])))
        Lm = max(len(s) for s in seqs); ids = torch.full((len(seqs), Lm), pad_id, dtype=torch.long); mask = torch.zeros((len(seqs), Lm), dtype=torch.long)
        for j, s in enumerate(seqs): ids[j, :len(s)] = torch.tensor(s); mask[j, :len(s)] = 1
        ids, mask = ids.to(device), mask.to(device)
        h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        ll = np.zeros((len(b), 4))
        for j, (e, c, cl, sl) in enumerate(meta):
            logits = model.lm_head(h[j, cl - 1:sl - 1]).float(); lp = logits.log_softmax(-1).gather(-1, ids[j, cl:sl].unsqueeze(-1)).sum()
            ll[e, c] = float(lp.item())
        for e, it in enumerate(b):
            l = ll[e]; ln = l / np.array(it["char_len"]); p, pn = int(np.argmax(l)), int(np.argmax(ln))
            res.append(dict(order=it["order"], ll=l.tolist(), pred=p, pred_norm=pn, label=it["label"], correct=int(p == it["label"]), correct_norm=int(pn == it["label"])))
    return res


def summarize_hs(res):
    if not res: return dict(n=0)
    return dict(n=len(res), acc=float(np.mean([r["correct"] for r in res])), acc_norm=float(np.mean([r["correct_norm"] for r in res])))
