"""Mansoor, Objective 3 PI2: grid search of TF-IDF parameters (validation split only).

One-factor-at-a-time search around Soorya's TF-IDF settings with one-vs-rest
Logistic Regression at the C selected earlier (C = 3, grid_C.csv). Each
configuration is selected by validation macro-F1 (tuned per-tag thresholds),
with validation MAP as the tie-breaker. If the best configuration differs from
the baseline, C is re-checked on it. Results are cached per configuration, so the
script can be resumed.

Usage: python scripts/tune_tfidf.py
Output: results/mansoor/tfidf_grid.csv, tfidf_best.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_split, load_categories                          # noqa: E402
from src.evaluate import evaluate, tune_thresholds                        # noqa: E402
from src.models import TFIDF                                              # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "mansoor"
CACHE = OUT / "tfidf_grid_cache"

BASE = dict(TFIDF)
CONFIGS = {
    "base":            {},
    "unigrams":        {"ngram_range": (1, 1)},
    "min_df2":         {"min_df": 2},
    "min_df10":        {"min_df": 10},
    "max_df0.3":       {"max_df": 0.3},
    "max_feat100k":    {"max_features": 100_000},
    "max_feat_none":   {"max_features": None},
    "no_sublinear":    {"sublinear_tf": False},
}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def run(name, params, C, train, val, cats):
    key = f"{name}_C{C:g}"
    f = CACHE / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text())
    t = time.time()
    vec = TfidfVectorizer(**params)
    X_tr = vec.fit_transform(train.texts).astype(np.float32)
    X_va = vec.transform(val.texts).astype(np.float32)
    for X in (X_tr, X_va):
        X.sum_duplicates(); X.sort_indices()
    t_vec = time.time() - t
    t = time.time()
    clf = OneVsRestClassifier(LogisticRegression(C=C, solver="liblinear"), n_jobs=2)
    clf.fit(X_tr, train.Y)
    t_fit = time.time() - t
    S = clf.predict_proba(X_va).astype(np.float32)
    res = evaluate(val.Y, S, val.ids, val.tags, cats, thresholds=tune_thresholds(val.Y, S))
    out = dict(config=name, C=C, n_features=int(X_tr.shape[1]),
               macro_F1_tuned=float(res.summary["macro_F1"]), micro_F1_tuned=float(res.summary["micro_F1"]),
               MAP=float(res.summary["MAP"]), P10=float(res.summary["P@10"]),
               ROC_AUC=float(res.summary["ROC-AUC"]), vec_s=round(t_vec, 1), fit_s=round(t_fit, 1),
               params={k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items() if k != "dtype"})
    f.write_text(json.dumps(out))
    log(f"{key}: macro-F1 {out['macro_F1_tuned']:.4f} MAP {out['MAP']:.4f} "
        f"({out['n_features']:,} feats, {t_vec:.0f}s + {t_fit:.0f}s)")
    return out


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    train, val, cats = load_split("train"), load_split("val"), load_categories()
    rows = [run(n, {**BASE, **p}, 3.0, train, val, cats) for n, p in CONFIGS.items()]
    best = max(rows, key=lambda r: (round(r["macro_F1_tuned"], 4), r["MAP"]))
    if best["config"] != "base":                      # re-check C on the winning features
        p = {**BASE, **CONFIGS[best["config"]]}
        for C in (1.0, 10.0):
            rows.append(run(best["config"], p, C, train, val, cats))
        best = max(rows, key=lambda r: (round(r["macro_F1_tuned"], 4), r["MAP"]))
    df = pd.DataFrame(rows).drop(columns="params").sort_values("macro_F1_tuned", ascending=False)
    df.to_csv(OUT / "tfidf_grid.csv", index=False)
    (OUT / "tfidf_best.json").write_text(json.dumps(best, indent=1))
    log(f"best: {best['config']} C={best['C']:g} macro-F1 {best['macro_F1_tuned']:.4f} MAP {best['MAP']:.4f}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
