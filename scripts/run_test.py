"""Final, one-time scoring of the frozen lyrics models on the TEST split (README 3.4).

Every model is configured exactly as chosen on validation; nothing is selected here.
For each model:
  1. fit on TRAIN only (same features and hyperparameters as the validation runs);
  2. score VAL and tune per-tag thresholds on VAL (same rule as before);
  3. score TEST once and report it with the fixed 0.5 and the val-tuned thresholds.
Artist-bootstrap 95% CIs and paired artist-bootstrap tests are computed on TEST.

Frozen settings (from the validation results in results/):
  popularity, random       reference baselines                        (Soorya)
  tfidf_lr                 TF-IDF + one-vs-rest LR, C = 1              (Soorya)
  tfidf_svm, tfidf_nb      TF-IDF + calibrated LinearSVC / MultinomialNB (Soorya)
  tfidf_lr_c3              TF-IDF + LR, C = 3 (grid on val)            (Mansoor)
  minilm, bge              first 256-token window, standardised, LR C = 0.1 (Mansoor)
  fusion3                  0.70 tfidf_lr_c3 + 0.15 minilm + 0.15 bge   (Mansoor)
  minilm_ft                MiniLM fine-tuned end-to-end, epoch 2       (Mansoor)
  fusion_ft                0.60 tfidf_lr_c3 + 0.40 minilm_ft           (Mansoor)

The embedding models need data/processed/emb_minilm and emb_bge from
scripts/embed_lyrics.py, so they run on the machine that holds those caches.
Scores are cached in results/test/scores/ (git-ignored), so the script can be
resumed, and summary rows from several machines are merged into one table.

Usage:
  python scripts/run_test.py --models popularity random tfidf_lr tfidf_svm tfidf_nb
  python scripts/run_test.py --models tfidf_lr_c3 minilm bge fusion3
  python scripts/run_test.py --models minilm_ft fusion_ft --ft-model-dir /path/to/minilm_torch
  python scripts/run_test.py --models all --n-boot 1000
"""
import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config as C                                                  # noqa: E402
from src.data import load_split, load_categories                             # noqa: E402
from src.evaluate import evaluate, tune_thresholds, bootstrap_ci, paired_bootstrap  # noqa: E402
from src.models import make_vectorizer, make_model, N_JOBS                   # noqa: E402

OUT = C.ROOT / "results" / "test"
SCORES = OUT / "scores"
TFIDF_MODELS = ["tfidf_lr", "tfidf_svm", "tfidf_nb", "tfidf_lr_c3"]
EMB_MODELS = {"minilm": "emb_minilm", "bge": "emb_bge"}
ALL = ["popularity", "random", *TFIDF_MODELS, *EMB_MODELS, "fusion3", "minilm_ft", "fusion_ft"]
FUSIONS = {"fusion3": {"tfidf_lr_c3": 0.70, "minilm": 0.15, "bge": 0.15},   # weights chosen on val
           "fusion_ft": {"tfidf_lr_c3": 0.60, "minilm_ft": 0.40}}
FT_EPOCH = 2                                                                # chosen on val
EMB_C = 0.1
# (A, B): A minus B; the first pair also gets per-tag AP tests with BH correction
PAIRS = [("tfidf_lr", "tfidf_svm"), ("tfidf_lr_c3", "tfidf_lr"), ("minilm", "tfidf_lr_c3"),
         ("bge", "tfidf_lr_c3"), ("fusion3", "tfidf_lr_c3"), ("minilm_ft", "tfidf_lr_c3"),
         ("minilm_ft", "minilm"), ("fusion_ft", "tfidf_lr_c3"), ("fusion_ft", "fusion3")]


def log(m):
    print(m, flush=True)


def check_disjoint(train, val, test):
    norm = lambda s: {a.strip().casefold() for a in s.artists}             # noqa: E731
    if norm(test) & (norm(train) | norm(val)):
        raise SystemExit("Artist overlap between test and train/val: refusing to score")
    if set(test.ids) & (set(train.ids) | set(val.ids)):
        raise SystemExit("Song overlap between test and train/val: refusing to score")


def save(name, S_val, S_test, th, fit_s):
    np.savez_compressed(SCORES / f"{name}.npz", val=S_val.astype(np.float32),
                        test=S_test.astype(np.float32), th=np.asarray(th, np.float32),
                        fit_s=fit_s)


def load(name):
    z = np.load(SCORES / f"{name}.npz")
    return z["val"].astype(float), z["test"].astype(float), z["th"].astype(float), float(z["fit_s"])


def emb_features(name, train, val, test):
    from run_mansoor_embeddings import pooled          # Mansoor's pooling, unchanged
    d = C.PROCESSED_DIR / EMB_MODELS[name]
    if not (d / "chunk_emb.npy").exists():
        raise SystemExit(f"{d} not found: run this model on the machine with the embedding cache")
    X = [pooled(d, s.ids)[0]["first"] for s in (train, val, test)]
    sc = StandardScaler().fit(X[0])
    return [sc.transform(x) for x in X]


def fit_emb_lr(Xtr, Ytr):
    try:
        from run_mansoor_embeddings import fit_lr       # torch L-BFGS, as on validation
        return fit_lr(Xtr, Ytr, EMB_C)[0]
    except ImportError:
        log("  torch not installed: using sklearn lbfgs (same objective, tiny numerical differences)")
        return OneVsRestClassifier(LogisticRegression(C=EMB_C, max_iter=1000), n_jobs=N_JOBS).fit(Xtr, Ytr)


def finetuned_scores(val, test, args):
    """Score Mansoor's frozen fine-tuned checkpoint (no training here)."""
    import torch
    from tokenizers import Tokenizer
    from run_mansoor_finetune import Tagger, first_window, predict
    if not args.ft_model_dir:
        raise SystemExit("minilm_ft needs --ft-model-dir (the PyTorch MiniLM folder used for fine-tuning)")
    ck = Path(args.ft_ckpt_dir)
    torch.set_num_threads(args.threads)
    tok = Tokenizer.from_file(str(Path(args.ft_model_dir) / "tokenizer.json"))
    tok.no_padding(); tok.no_truncation()
    model = Tagger(args.ft_model_dir, len(test.tags), 0.1)
    model.load_state_dict(torch.load(ck / f"model_ep{FT_EPOCH}.pt", map_location="cpu"))
    cached = ck / f"val_scores_ep{FT_EPOCH}.npy"
    S_va = np.load(cached).astype(float) if cached.exists() else predict(model, first_window(tok, val.texts, 256))
    S_te = predict(model, first_window(tok, test.texts, 256))
    return S_va, S_te.astype(float)


def score_model(name, train, val, test, X, args=None):
    """Return (S_val, S_test, fit seconds). X caches the TF-IDF matrices."""
    t0 = time.time()
    if name in TFIDF_MODELS:
        if "tfidf" not in X:
            t = time.time()
            vec = make_vectorizer()
            X["tfidf"] = (vec.fit_transform(train.texts), vec.transform(val.texts), vec.transform(test.texts))
            log(f"  TF-IDF fitted on train: {X['tfidf'][0].shape[1]:,} features ({time.time() - t:.0f}s)")
        Xtr, Xva, Xte = X["tfidf"]
        if name == "tfidf_lr_c3":
            m = OneVsRestClassifier(LogisticRegression(C=3.0, solver="liblinear"), n_jobs=N_JOBS)
        else:
            m = make_model(name, train.artists)
        m.fit(Xtr, train.Y)
        return m.predict_proba(Xva), m.predict_proba(Xte), time.time() - t0
    if name in EMB_MODELS:
        Xtr, Xva, Xte = emb_features(name, train, val, test)
        m = fit_emb_lr(Xtr, train.Y)
        return m.predict_proba(Xva), m.predict_proba(Xte), time.time() - t0
    if name == "minilm_ft":
        S_va, S_te = finetuned_scores(val, test, args)
        return S_va, S_te, time.time() - t0
    if name in FUSIONS:
        W = FUSIONS[name]
        missing = [p for p in W if not (SCORES / f"{p}.npz").exists()]
        if missing:
            raise SystemExit(f"{name} needs the test scores of {missing} first")
        parts = {p: load(p) for p in W}
        return (sum(w * parts[p][0] for p, w in W.items()),
                sum(w * parts[p][1] for p, w in W.items()), 0.0)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["all"], choices=ALL + ["all"])
    ap.add_argument("--n-boot", type=int, default=1000, help="artist-bootstrap resamples")
    ap.add_argument("--force", action="store_true", help="refit even if cached scores exist")
    ap.add_argument("--ft-model-dir", help="PyTorch MiniLM folder (config.json, model.safetensors, tokenizer.json)")
    ap.add_argument("--ft-ckpt-dir", default=str(C.PROCESSED_DIR / "finetune_minilm"))
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    models = ALL if "all" in args.models else [m for m in ALL if m in args.models]
    models = [m for m in models if m not in FUSIONS] + [m for m in models if m in FUSIONS]  # parts first
    OUT.mkdir(parents=True, exist_ok=True); SCORES.mkdir(exist_ok=True)

    train, val, test = load_split("train"), load_split("val"), load_split("test")
    check_disjoint(train, val, test)
    cats = load_categories()
    log(f"train {len(train.ids):,} / val {len(val.ids):,} / test {len(test.ids):,} songs, K = {len(test.tags)}")
    prev = train.Y.mean(axis=0)
    n_top = int(np.median(train.Y.sum(axis=1)))
    rng = np.random.default_rng(C.SEED)

    rows, cat_rows, X = [], [], {}
    for name in models:
        log(f"\n== {name}")
        if name == "popularity":
            S_te = np.tile(prev, (len(test.ids), 1))
            P = np.zeros(test.Y.shape, bool); P[:, np.argsort(-prev)[:n_top]] = True
            variants, fit_s, th = [("top_n", P)], 0.0, None
        elif name == "random":
            S_te = rng.random(test.Y.shape)
            variants, fit_s, th = [("prevalence", rng.random(test.Y.shape) < prev)], 0.0, None
        else:
            if (SCORES / f"{name}.npz").exists() and not args.force:
                S_va, S_te, th, fit_s = load(name)
                log("  using cached scores")
            else:
                S_va, S_te, fit_s = score_model(name, train, val, test, X, args)
                th = tune_thresholds(val.Y, S_va)          # thresholds come from VAL only
                save(name, S_va, S_te, th, fit_s)
            r_val = evaluate(val.Y, S_va, val.ids, val.tags, cats, thresholds=th).summary
            variants = [("fixed_0.5", S_te >= 0.5), ("tuned_on_val", S_te >= th)]

        for label, P in variants:
            res = evaluate(test.Y, S_te, test.ids, test.tags, cats, pred=P)
            row = {"model": name, "thresholds": label, **res.summary, "fit_s": round(fit_s, 1)}
            if label in ("tuned_on_val", "top_n", "prevalence"):
                if th is not None:
                    row.update({"val_macro_F1": r_val["macro_F1"], "val_MAP": r_val["MAP"]})
                if args.n_boot:
                    ci = bootstrap_ci(test.Y, S_te, P, test.ids, test.artists, n_boot=args.n_boot, seed=C.SEED)
                    row.update({"macro_F1_lo": ci["macro_F1_CI"][0], "macro_F1_hi": ci["macro_F1_CI"][1],
                                "MAP_lo": ci["MAP_CI"][0], "MAP_hi": ci["MAP_CI"][1]})
                res.per_tag.to_csv(OUT / f"{name}_per_tag_test.csv", index=False)
                cat_rows.append(res.per_category.assign(model=name))
            rows.append(row)
            log(f"  [{label}] macro-F1 {res.summary['macro_F1']:.3f}  micro-F1 {res.summary['micro_F1']:.3f}  "
                f"MAP {res.summary['MAP']:.3f}  P@10 {res.summary['P@10']:.3f}  AUC {res.summary['ROC-AUC']:.3f}")

    # merge with rows written by other machines (e.g. the embedding models)
    new = pd.DataFrame(rows)
    f = OUT / "summary_test.csv"
    if f.exists():
        old = pd.read_csv(f)
        new = pd.concat([old[~old.model.isin(new.model)], new], ignore_index=True)
    new["order"] = new.model.map({m: i for i, m in enumerate(ALL)})
    new = new.sort_values(["order", "thresholds"]).drop(columns="order")
    new.to_csv(f, index=False)
    if cat_rows:
        fc = OUT / "per_category_test.csv"
        pc = pd.concat(cat_rows, ignore_index=True)
        if fc.exists():
            old = pd.read_csv(fc)
            pc = pd.concat([old[~old.model.isin(pc.model)], pc], ignore_index=True)
        pc.to_csv(fc, index=False)

    # paired artist-bootstrap tests on TEST (val-tuned thresholds)
    fp = OUT / "paired_tests_test.json"
    tests = json.load(open(fp)) if fp.exists() else {}
    for i, (a, b) in enumerate(PAIRS):
        if not ((SCORES / f"{a}.npz").exists() and (SCORES / f"{b}.npz").exists()):
            continue
        if a not in models and b not in models and f"{a}_minus_{b}" in tests:
            continue
        _, Sa, tha, _ = load(a); _, Sb, thb, _ = load(b)
        r = paired_bootstrap(test.Y, Sa, Sa >= tha, Sb, Sb >= thb, test.ids, test.artists,
                             n_boot=args.n_boot or 1000, seed=C.SEED, per_tag=(i == 0))
        if i == 0:
            pt = r.pop("per_tag").assign(tag=test.tags)
            pt.to_csv(OUT / f"per_tag_tests_{a}_vs_{b}_test.csv", index=False)
            r["tags_A_better_q05"] = int(((pt.q_BH < .05) & (pt.AP_diff > 0)).sum())
            r["tags_B_better_q05"] = int(((pt.q_BH < .05) & (pt.AP_diff < 0)).sum())
        tests[f"{a}_minus_{b}"] = r
        log(f"{a} - {b}: macro-F1 {r['macro_F1']['diff']:+.4f} {np.round(r['macro_F1']['CI'], 4)} "
            f"p={r['macro_F1']['p']:.3f} | MAP {r['MAP']['diff']:+.4f} {np.round(r['MAP']['CI'], 4)} "
            f"p={r['MAP']['p']:.3f}")
    json.dump(tests, open(fp, "w"), indent=1)

    cols = ["model", "thresholds", "macro_F1", "macro_F1_lo", "macro_F1_hi", "micro_F1", "hamming_loss",
            "MAP", "MAP_lo", "MAP_hi", "P@10", "R-precision", "ROC-AUC", "val_macro_F1", "val_MAP"]
    t = new[[c for c in cols if c in new.columns]].round(3)
    md = ["# Frozen models on the TEST split (scored once)", "",
          "Fitted on train; thresholds tuned on val; CIs: artist bootstrap on test.", "",
          "| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    md += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    (OUT / "summary_test.md").write_text("\n".join(md) + "\n")
    info_f = OUT / "run_info.json"
    info = json.load(open(info_f)) if info_f.exists() else {"runs": []}
    info["runs"].append({"utc": datetime.now(timezone.utc).isoformat(), "host": platform.node(),
                         "models": models, "n_boot": args.n_boot, "seed": C.SEED,
                         "n_train": len(train.ids), "n_val": len(val.ids), "n_test": len(test.ids),
                         "fusion_weights": FUSIONS, "ft_epoch": FT_EPOCH, "emb_C": EMB_C})
    json.dump(info, open(info_f, "w"), indent=1)
    log("\n" + "\n".join(md) + f"\n\nSaved to {OUT}")


if __name__ == "__main__":
    main()
