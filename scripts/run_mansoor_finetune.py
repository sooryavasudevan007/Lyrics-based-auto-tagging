"""Mansoor, Objective 1 PI5: fine-tune a small transformer end-to-end for multi-label tagging.

all-MiniLM-L6-v2 (the same weights as the frozen-embedding runs) gets a 112-way sigmoid head
on mean-pooled token states, and the whole network is trained with binary cross-entropy on
the frozen training split. Input is the first 256-token window of each lyric, i.e. the same
text the frozen "first window" MiniLM model saw, so the comparison isolates fine-tuning.

Protocol (README 3.4): the epoch is chosen by validation macro-F1 (MAP as tie-breaker), then
per-tag thresholds are tuned on validation. No test songs are read. Results are compared with
TF-IDF + LR (C = 3), the frozen MiniLM + LR model, and a TF-IDF + fine-tuned late fusion.

Needs: data/processed/songs.jsonl.gz (scripts/prepare_frozen_data.py), a PyTorch copy of
all-MiniLM-L6-v2 in --model-dir (config.json, model.safetensors, tokenizer.json), and the
cached TF-IDF validation scores results/mansoor/grid_C3_val_scores.npy
(scripts/run_mansoor_chains.py). If results/mansoor/minilm_first_C0.1_val_scores.npy exists
(scripts/run_mansoor_embeddings.py) the frozen model is also compared with a paired test.

Training is resumable: a checkpoint is written to --ckpt-dir every --ckpt-every steps.

Usage: python scripts/run_mansoor_finetune.py --model-dir /path/to/minilm_torch [--epochs 2]
Output: results/mansoor/summary_finetune.csv/.md, finetune_epochs.csv, finetune_info.json,
        paired_bootstrap_finetune.json, emb_finetune_*_per_tag.csv / _per_category.csv
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer
from transformers import BertModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config as C                                              # noqa: E402
from src.data import load_split, load_categories                         # noqa: E402
from src.evaluate import evaluate, tune_thresholds                       # noqa: E402
from run_mansoor_chains import paired_bootstrap                          # noqa: E402

OUT = C.ROOT / "results" / "mansoor"
CLS, SEP = 101, 102


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def first_window(tok, texts, max_len):
    """Same windowing as scripts/embed_lyrics.py: [CLS] + first max_len-2 tokens + [SEP]."""
    out = []
    for s in range(0, len(texts), 2000):
        for e in tok.encode_batch(texts[s:s + 2000], add_special_tokens=False):
            out.append(np.array([CLS] + e.ids[:max_len - 2] + [SEP], dtype=np.int64))
    return out


def pad(seqs):
    L = max(len(s) for s in seqs)
    ii = np.zeros((len(seqs), L), dtype=np.int64)
    for r, s in enumerate(seqs):
        ii[r, :len(s)] = s
    ii = torch.from_numpy(ii)
    return ii, (ii > 0).long()


class Tagger(torch.nn.Module):
    def __init__(self, model_dir, K, dropout):
        super().__init__()
        self.enc = BertModel.from_pretrained(model_dir, add_pooling_layer=False)
        self.drop = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, K)

    def forward(self, ii, mm):
        h = self.enc(input_ids=ii, attention_mask=mm).last_hidden_state
        m = mm.unsqueeze(-1).float()
        return self.head(self.drop((h * m).sum(1) / m.sum(1)))     # mean pooling, as Sentence-BERT


def batches(lens, batch, rng):
    """Shuffled batches of similar length (less padding): sort within pools of 50 batches."""
    order = rng.permutation(len(lens))
    pool = batch * 50
    out = []
    for s in range(0, len(order), pool):
        p = order[s:s + pool]
        p = p[np.argsort(lens[p], kind="stable")]
        out += [p[i:i + batch] for i in range(0, len(p), batch)]
    return [out[i] for i in rng.permutation(len(out))]


@torch.no_grad()
def predict(model, seqs, batch=64):
    model.eval()
    lens = np.array([len(s) for s in seqs])
    order = np.argsort(-lens, kind="stable")
    S = np.zeros((len(seqs), model.head.out_features), dtype=np.float32)
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        S[idx] = torch.sigmoid(model(*pad([seqs[i] for i in idx]))).numpy()
    model.train()
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ckpt-dir", default=str(C.PROCESSED_DIR / "finetune_minilm"))
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5, help="encoder learning rate")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=float, default=0.06, help="fraction of steps")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ckpt-every", type=int, default=300)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only N train/val songs")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(C.SEED)
    ck = Path(args.ckpt_dir); ck.mkdir(parents=True, exist_ok=True)
    out = OUT if not args.limit else ck / "smoke"; out.mkdir(parents=True, exist_ok=True)

    train, val, cats = load_split("train"), load_split("val"), load_categories()
    if args.limit:
        for s in (train, val):
            s.ids, s.artists, s.texts, s.Y = (s.ids[:args.limit], s.artists[:args.limit],
                                              s.texts[:args.limit], s.Y[:args.limit])
    K = len(train.tags)
    tok = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    tok.no_padding(); tok.no_truncation()
    Xtr, Xva = first_window(tok, train.texts, args.max_len), first_window(tok, val.texts, args.max_len)
    lens = np.array([len(s) for s in Xtr])
    Ytr = torch.from_numpy(train.Y.astype(np.float32))
    log(f"train {len(Xtr):,}  val {len(Xva):,}  K={K}  median window {int(np.median(lens))} tokens")

    model = Tagger(args.model_dir, K, args.dropout)
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": args.lr},
                             {"params": list(model.head.parameters()), "lr": args.head_lr}],
                            weight_decay=0.01)
    steps_per_epoch = math.ceil(len(Xtr) / args.batch)
    total, warm = steps_per_epoch * args.epochs, int(args.warmup * steps_per_epoch * args.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * max(0.0, (total - s) / max(1, total - warm)))

    state = {"epoch": 0, "step": 0, "train_s": 0.0, "epochs": []}
    if (ck / "last.pt").exists():
        z = torch.load(ck / "last.pt", weights_only=False)
        model.load_state_dict(z["model"]); opt.load_state_dict(z["opt"]); sched.load_state_dict(z["sched"])
        state = z["state"]
        log(f"resumed at epoch {state['epoch']} step {state['step']}")

    def save():
        tmp = ck / "last.pt.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "state": state}, tmp)
        tmp.replace(ck / "last.pt")

    model.train()
    while state["epoch"] < args.epochs:
        ep = state["epoch"]
        plan = batches(lens, args.batch, np.random.default_rng(C.SEED + ep))
        t0, run, n_since = time.time(), [], 0
        for i in range(state["step"], len(plan)):
            idx = plan[i]
            logits = model(*pad([Xtr[j] for j in idx]))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, Ytr[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            run.append(loss.item()); state["step"] = i + 1; n_since += 1
            if (i + 1) % 100 == 0:
                el = time.time() - t0
                log(f"  ep {ep + 1} step {i + 1}/{len(plan)}  loss {np.mean(run[-100:]):.4f}  "
                    f"{n_since * args.batch / el:.1f} songs/s  "
                    f"eta {(len(plan) - i - 1) * el / n_since / 60:.0f} min")
            if (i + 1) % args.ckpt_every == 0:
                state["train_s"] += time.time() - t0
                save(); t0 = time.time(); run = run[-100:]; n_since = 0
        state["train_s"] += time.time() - t0
        t = time.time()
        S = predict(model, Xva)
        pred_s = time.time() - t
        np.save(ck / f"val_scores_ep{ep + 1}.npy", S)
        torch.save(model.state_dict(), ck / f"model_ep{ep + 1}.pt")
        r = evaluate(val.Y, S, val.ids, val.tags, cats, thresholds=tune_thresholds(val.Y, S))
        state["epochs"].append({"epoch": ep + 1, "macro_F1_tuned": r.summary["macro_F1"],
                                "MAP": r.summary["MAP"], "ROC-AUC": r.summary["ROC-AUC"],
                                "train_s_cum": round(state["train_s"], 1), "val_predict_s": round(pred_s, 1)})
        log(f"epoch {ep + 1}: tuned macro-F1 {r.summary['macro_F1']:.4f}  MAP {r.summary['MAP']:.4f}  "
            f"AUC {r.summary['ROC-AUC']:.4f}")
        state["epoch"] += 1; state["step"] = 0
        save()

    ep_df = pd.DataFrame(state["epochs"])
    ep_df.to_csv(out / "finetune_epochs.csv", index=False)
    best_ep = int(ep_df.sort_values(["macro_F1_tuned", "MAP"], ascending=False).iloc[0]["epoch"])
    S_ft = np.load(ck / f"val_scores_ep{best_ep}.npy").astype(float)
    name_ft = f"minilm_finetuned_ep{best_ep}"
    np.save(out / f"{name_ft}_val_scores.npy", S_ft.astype(np.float32))
    log(f"selected epoch {best_ep}")

    if args.limit:
        log("smoke test done (no comparison)"); return

    models = {"tfidf_lr_C3": np.load(OUT / "grid_C3_val_scores.npy").astype(float)}
    frozen_f = OUT / "minilm_first_C0.1_val_scores.npy"
    if frozen_f.exists():
        models["minilm_first_C0.1"] = np.load(frozen_f).astype(float)
    models[name_ft] = S_ft

    rows, th = [], {}
    for name, S in models.items():
        th[name] = tune_thresholds(val.Y, S)
        r = evaluate(val.Y, S, val.ids, val.tags, cats, thresholds=th[name])
        r0 = evaluate(val.Y, S, val.ids, val.tags, cats, thresholds=0.5)
        rows.append({"model": name, **r.summary, "macro_F1_fixed_0.5": r0.summary["macro_F1"]})
        if name == name_ft:
            r.per_tag.to_csv(out / f"emb_{name}_per_tag.csv", index=False)
            r.per_category.assign(model=name).to_csv(out / f"emb_{name}_per_category.csv", index=False)

    best_f = None                                   # late fusion with TF-IDF, weight chosen on val
    for w in (0.5, 0.6, 0.7, 0.8):
        S = w * models["tfidf_lr_C3"] + (1 - w) * S_ft
        r = evaluate(val.Y, S, val.ids, val.tags, cats, thresholds=tune_thresholds(val.Y, S))
        if best_f is None or (r.summary["macro_F1"], r.summary["MAP"]) > best_f[0]:
            best_f = ((r.summary["macro_F1"], r.summary["MAP"]), w, S, r)
    _, w, S_fu, r = best_f
    name_fu = f"fusion_tfidf_finetuned_w{w}"
    th[name_fu] = tune_thresholds(val.Y, S_fu)
    rows.append({"model": name_fu, **r.summary,
                 "macro_F1_fixed_0.5": evaluate(val.Y, S_fu, val.ids, val.tags, cats).summary["macro_F1"]})
    models[name_fu] = S_fu

    def pb(a, b):
        return paired_bootstrap(val.Y, models[a], models[b], th[a], th[b], val.ids, val.artists,
                                args.n_boot, C.SEED)
    tests = {"finetuned_minus_tfidf": pb("tfidf_lr_C3", name_ft),
             "fusion_tfidf_finetuned_minus_tfidf": pb("tfidf_lr_C3", name_fu)}
    if "minilm_first_C0.1" in models:
        tests["finetuned_minus_frozen_minilm"] = pb("minilm_first_C0.1", name_ft)
    json.dump(tests, open(out / "paired_bootstrap_finetune.json", "w"), indent=1)
    for k, v in tests.items():
        log(f"{k}: {v}")

    s = pd.DataFrame(rows)
    s.to_csv(out / "summary_finetune.csv", index=False)
    cols = ["model", "micro_F1", "macro_F1", "macro_F1_fixed_0.5", "hamming_loss", "MAP", "P@10",
            "R-precision", "ROC-AUC"]
    md = ["# Mansoor: fine-tuned MiniLM (Obj. 1 PI5; validation split, tuned thresholds)", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in s[cols].round(4).itertuples(index=False)]
    md += ["", "Epochs (validation, tuned thresholds):", "",
           "| " + " | ".join(ep_df.columns) + " |", "|" + "---|" * len(ep_df.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in ep_df.round(4).itertuples(index=False)]
    (out / "summary_finetune.md").write_text("\n".join(md) + "\n")
    info = {k: v for k, v in vars(args).items()}
    info.update({"selected_epoch": best_ep, "fusion_weight_tfidf": w, "train_songs": len(Xtr),
                 "train_hours": round(state["train_s"] / 3600, 2), "torch": torch.__version__,
                 "model": "sentence-transformers/all-MiniLM-L6-v2 weights (fp32), PyTorch BertModel",
                 "test_evaluated": False})
    json.dump(info, open(out / "finetune_info.json", "w"), indent=1)
    print(s[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
