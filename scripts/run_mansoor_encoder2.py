"""Mansoor, Objective 1 PI3: second sentence encoder (bge-small-en-v1.5) vs MiniLM and TF-IDF.

Both encoders see the same input (the first 256-token window of each lyric, which was the
best MiniLM pooling in run_mansoor_embeddings.py) and the same classifier (one-vs-rest
L2 logistic regression, C chosen on validation). Validation split only.

Needs: scripts/embed_lyrics.py output in data/processed/emb_bge (run with --max-chunks 1
--pooling cls) and the cached MiniLM / TF-IDF validation scores in results/mansoor/.

Usage: python scripts/run_mansoor_encoder2.py [--n-boot 200]
Output: results/mansoor/summary_encoders.csv/.md, paired_bootstrap_encoders.json,
        emb_bge_*_per_tag.csv / _per_category.csv, encoder_cost.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config as C                                              # noqa: E402
from src.data import load_split, load_categories                         # noqa: E402
from src.evaluate import evaluate, tune_thresholds                       # noqa: E402
from run_mansoor_chains import paired_bootstrap                          # noqa: E402
from run_mansoor_embeddings import pooled, fit_lr, log, OUT              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default=str(C.PROCESSED_DIR / "emb_bge"))
    ap.add_argument("--c-grid", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    ap.add_argument("--n-boot", type=int, default=200)
    args = ap.parse_args()

    train, val, cats = load_split("train"), load_split("val"), load_categories()
    emb_dir = Path(args.emb_dir)
    Xtr = pooled(emb_dir, train.ids)[0]["first"]
    Xva = pooled(emb_dir, val.ids)[0]["first"]
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)

    best = None
    for c in args.c_grid:
        m, fit_s = fit_lr(Xtr, train.Y, c)
        S = m.predict_proba(Xva)
        r = evaluate(val.Y, S, val.ids, val.tags, cats, thresholds=tune_thresholds(val.Y, S))
        log(f"  bge C={c}: tuned macro-F1 {r.summary['macro_F1']:.4f} MAP {r.summary['MAP']:.4f}")
        if best is None or (r.summary["macro_F1"], r.summary["MAP"]) > best[0]:
            best = ((r.summary["macro_F1"], r.summary["MAP"]), c, S, fit_s)
    _, c_bge, S_bge, fit_bge = best
    name_bge = f"bge_first_C{c_bge:g}"
    np.save(OUT / f"{name_bge}_val_scores.npy", S_bge.astype(np.float32))

    S_minilm = np.load(OUT / "minilm_first_C0.1_val_scores.npy").astype(float)
    S_tfidf = np.load(OUT / "grid_C3_val_scores.npy").astype(float)

    rows = []
    th = {}
    for name, S, fit_s in (("tfidf_lr_C3", S_tfidf, None), ("minilm_first_C0.1", S_minilm, None),
                           (name_bge, S_bge, fit_bge)):
        th[name] = tune_thresholds(val.Y, S)
        r = evaluate(val.Y, S, val.ids, val.tags, cats, thresholds=th[name])
        rows.append({"model": name, **r.summary, "fit_s": None if fit_s is None else round(fit_s, 1)})
        if name == name_bge:
            r.per_tag.to_csv(OUT / f"emb_{name}_per_tag.csv", index=False)
            r.per_category.assign(model=name).to_csv(OUT / f"emb_{name}_per_category.csv", index=False)

    # late fusion of TF-IDF with each encoder, and with both (weights chosen on validation)
    def fuse(parts, label):
        best_f = None
        for w in (0.5, 0.6, 0.7, 0.8):
            rest = (1 - w) / (len(parts) - 1)
            S = w * parts[0] + sum(rest * p for p in parts[1:])
            r = evaluate(val.Y, S, val.ids, val.tags, cats, thresholds=tune_thresholds(val.Y, S))
            if best_f is None or (r.summary["macro_F1"], r.summary["MAP"]) > best_f[0]:
                best_f = ((r.summary["macro_F1"], r.summary["MAP"]), w, S, r)
        _, w, S, r = best_f
        name = f"fusion_{label}_w{w}"
        rows.append({"model": name, **r.summary, "fit_s": 0.0})
        th[name] = tune_thresholds(val.Y, S)
        return name, S

    fb, S_fb = fuse([S_tfidf, S_bge], "tfidf_bge")
    f3, S_f3 = fuse([S_tfidf, S_minilm, S_bge], "tfidf_minilm_bge")

    def pb(a, Sa, b, Sb):
        return paired_bootstrap(val.Y, Sa, Sb, th[a], th[b], val.ids, val.artists, args.n_boot, C.SEED)

    tests = {
        "bge_minus_minilm": pb("minilm_first_C0.1", S_minilm, name_bge, S_bge),
        "bge_minus_tfidf": pb("tfidf_lr_C3", S_tfidf, name_bge, S_bge),
        "fusion_tfidf_bge_minus_tfidf": pb("tfidf_lr_C3", S_tfidf, fb, S_fb),
        "fusion_3way_minus_tfidf": pb("tfidf_lr_C3", S_tfidf, f3, S_f3),
    }
    json.dump(tests, open(OUT / "paired_bootstrap_encoders.json", "w"), indent=1)
    for k, v in tests.items():
        log(f"{k}: {v}")

    s = pd.DataFrame(rows)
    s.to_csv(OUT / "summary_encoders.csv", index=False)
    cols = ["model", "micro_F1", "macro_F1", "hamming_loss", "MAP", "P@10", "R-precision", "ROC-AUC", "fit_s"]
    md = ["# Mansoor: second sentence encoder (validation split, tuned thresholds)", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in s[cols].round(4).itertuples(index=False)]
    (OUT / "summary_encoders.md").write_text("\n".join(md) + "\n")

    cost = {}
    for d in ("emb_minilm", "emb_bge"):
        p = C.PROCESSED_DIR / d
        if (p / "info.json").exists():
            cost[d] = {**json.load(open(p / "info.json")),
                       "chunk_emb_MB": round((p / "chunk_emb.npy").stat().st_size / 1e6, 1)}
    json.dump(cost, open(OUT / "encoder_cost.json", "w"), indent=1)
    print(s[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
