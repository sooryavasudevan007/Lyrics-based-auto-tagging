"""Audio-only vs audio+lyrics with two classifiers, scored once on the TEST songs of the 10k audio subset.

Answers the progress-report feedback: compare audio-only and audio+lyrics over different models.
Inputs, all frozen before this run:
  results/Harish/audio_subset.csv        fixed 10k songs (6,857 train / 1,555 val / 1,588 test)
  results/Harish/audio/features_all.csv.gz  53 MFCC/spectral statistics per clip (all 10k songs)
  VGGish embeddings                      optional: needs the clips and the VGGish SavedModel
                                         (Harish's run_audio_fusion.py; reuses its embedding cache)
Lyrics: TF-IDF + stylistic features (matched_tfidf_style_lr, the lyrics model Harish chose on val).
Classifiers: logistic regression (C = 1, as before) and a sigmoid-calibrated linear SVM
(5-fold, grouped by artist), the same second classifier as the lyrics baselines.
Protocol: fit on the subset's train songs; choose fusion weights and per-tag thresholds on its
val songs (the LR + VGGish weight 0.3 is the one already frozen on val); score test once.

Usage:
  python scripts/run_audio_test.py                       # MFCC only
  python scripts/run_audio_test.py --vggish-model PATH --audio-dir PATH   # also VGGish
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import Normalizer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config as C                                                    # noqa: E402
from src.data import load_split, load_categories                               # noqa: E402
from src.evaluate import evaluate, tune_thresholds, bootstrap_ci, paired_bootstrap  # noqa: E402
from src.experiment_utils import fit_lr, subset_split                          # noqa: E402
from src.models import make_model, make_vectorizer                             # noqa: E402
from src.stylistic import FEATURE_NAMES, extract_features                      # noqa: E402
from src.audio_features import AUDIO_FEATURE_NAMES                             # noqa: E402

H = C.ROOT / "results" / "Harish"
OUT = H / "audio_test"
WEIGHTS = np.arange(1, 10) / 10          # interior audio weights only: both modalities must be used
FROZEN_WEIGHTS = {("vggish", "lr"): json.loads((H / "audio_fusion" / "run_info.json").read_text())["audio_weight"]}


def log(m):
    print(m, flush=True)


def lyrics_features(train, val, test):
    """TF-IDF + normalised stylistic features, fitted on train (as matched_tfidf_style_lr)."""
    vec = make_vectorizer()
    T = [vec.fit_transform(train.texts), vec.transform(val.texts), vec.transform(test.texts)]
    sc, nm = StandardScaler(), Normalizer()
    S = [extract_features(s.texts)[FEATURE_NAMES] for s in (train, val, test)]
    S = [sc.fit_transform(S[0]), sc.transform(S[1]), sc.transform(S[2])]
    return [hstack([t, csr_matrix(nm.transform(s))], format="csr") for t, s in zip(T, S)]


def scaled(values, train, val, test):
    sc = StandardScaler().fit(values.loc[train.ids])
    return [sc.transform(values.loc[s.ids]) for s in (train, val, test)]


def vggish(args, ids):
    from run_audio_fusion import embed_songs, verify_model
    verify_model(args.vggish_model)
    ns = SimpleNamespace(audio_dir=args.audio_dir, vggish_model=args.vggish_model,
                         clip_checksums=H / "audio" / "clip_checksums.csv", output_dir=H / "audio_fusion")
    checksums = pd.read_csv(ns.clip_checksums, dtype=str).set_index("id")
    return pd.DataFrame(embed_songs(ns, ids, checksums), index=ids)


def fit_scores(clf, X, train):
    Xtr, Xva, Xte = X
    if clf == "lr":
        m = fit_lr(Xtr, train.Y)
    else:
        m = make_model("tfidf_svm", train.artists).fit(Xtr, train.Y)
    return m.predict_proba(Xva), m.predict_proba(Xte)


def choose_weight(val, Sa, Sl):
    """Harish's rule: best val macro-F1, then MAP, then the smaller audio weight."""
    rows = []
    for w in WEIGHTS:
        S = w * Sa + (1 - w) * Sl
        r = evaluate(val.Y, S, val.ids, val.tags, {}, thresholds=tune_thresholds(val.Y, S)).summary
        rows.append((-r["macro_F1"], -r["MAP"], w))
    return sorted(rows)[0][2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vggish-model", type=Path, help="Google VGGish v1 SavedModel directory")
    ap.add_argument("--audio-dir", type=Path, default=C.M4A_DIR / "audios")
    ap.add_argument("--classifiers", nargs="+", default=["lr", "svm"], choices=["lr", "svm"])
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    m = pd.read_csv(H / "audio_subset.csv", dtype=str, keep_default_na=False)
    ids = {s: m.loc[m.split == s, "id"].tolist() for s in ("train", "val", "test")}
    train, val, test = (subset_split(load_split(s), ids[s]) for s in ("train", "val", "test"))
    norm = lambda s: {a.strip().casefold() for a in s.artists}                  # noqa: E731
    assert not norm(test) & (norm(train) | norm(val)), "artist overlap"
    cats = load_categories()
    log(f"audio subset: train {len(train.ids):,} / val {len(val.ids):,} / test {len(test.ids):,}")

    feats = {"lyrics": lyrics_features(train, val, test)}
    mf = pd.read_csv(H / "audio" / "features_all.csv.gz", dtype={"id": str}).set_index("id")[AUDIO_FEATURE_NAMES]
    feats["mfcc"] = scaled(mf, train, val, test)
    if args.vggish_model:
        feats["vggish"] = scaled(vggish(args, ids["train"] + ids["val"] + ids["test"]), train, val, test)
    else:
        log("no --vggish-model: running lyrics and MFCC only")

    scores, rows, cat_rows, weights = {}, [], [], {}
    for clf in args.classifiers:
        for f in feats:
            t = time.time()
            scores[(f, clf)] = fit_scores(clf, feats[f], train)
            log(f"{f:7s} {clf}: fitted in {time.time() - t:.0f}s")
        for a in [f for f in feats if f != "lyrics"]:
            w = FROZEN_WEIGHTS.get((a, clf)) or choose_weight(val, scores[(a, clf)][0], scores[("lyrics", clf)][0])
            weights[f"{a}+lyrics_{clf}"] = float(w)
            scores[(f"{a}+lyrics", clf)] = tuple(w * sa + (1 - w) * sl for sa, sl in
                                                 zip(scores[(a, clf)], scores[("lyrics", clf)]))
            log(f"{a}+lyrics {clf}: audio weight {w}")

    for (inp, clf), (S_va, S_te) in scores.items():
        th = tune_thresholds(val.Y, S_va)
        rv = evaluate(val.Y, S_va, val.ids, val.tags, cats, thresholds=th).summary
        res = evaluate(test.Y, S_te, test.ids, test.tags, cats, thresholds=th)
        ci = bootstrap_ci(test.Y, S_te, S_te >= th, test.ids, test.artists, n_boot=args.n_boot, seed=C.SEED)
        rows.append({"input": inp, "classifier": clf, "val_macro_F1": rv["macro_F1"], "val_MAP": rv["MAP"],
                     "val_ROC-AUC": rv["ROC-AUC"], **res.summary,
                     "macro_F1_lo": ci["macro_F1_CI"][0], "macro_F1_hi": ci["macro_F1_CI"][1],
                     "MAP_lo": ci["MAP_CI"][0], "MAP_hi": ci["MAP_CI"][1]})
        cat_rows.append(res.per_category.assign(input=inp, classifier=clf))
        scores[(inp, clf)] = (S_va, S_te, th)
        log(f"{inp:13s} {clf}: test macro-F1 {res.summary['macro_F1']:.3f}  MAP {res.summary['MAP']:.3f}  "
            f"AUC {res.summary['ROC-AUC']:.3f}   (val {rv['macro_F1']:.3f} / {rv['MAP']:.3f})")

    tests = {}
    for clf in args.classifiers:
        for a in [f for f in feats if f != "lyrics"]:
            for x, y in [(f"{a}+lyrics", "lyrics"), (f"{a}+lyrics", a), (a, "lyrics")]:
                _, Sx, tx = scores[(x, clf)]; _, Sy, ty = scores[(y, clf)]
                r = paired_bootstrap(test.Y, Sx, Sx >= tx, Sy, Sy >= ty, test.ids, test.artists,
                                     n_boot=args.n_boot, seed=C.SEED)
                tests[f"{clf}: {x} minus {y}"] = r
                log(f"{clf}: {x} - {y}: macro-F1 {r['macro_F1']['diff']:+.3f} {np.round(r['macro_F1']['CI'], 3)} "
                    f"p={r['macro_F1']['p']:.3f} | MAP {r['MAP']['diff']:+.3f} {np.round(r['MAP']['CI'], 3)}")

    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "summary_test.csv", index=False)
    pd.concat(cat_rows).to_csv(OUT / "per_category_test.csv", index=False)
    json.dump(tests, open(OUT / "paired_tests_test.json", "w"), indent=1, default=float)
    json.dump({"utc": datetime.now(timezone.utc).isoformat(), "split": "test", "test_evaluated": True,
               "n": {k: len(v) for k, v in ids.items()}, "fusion_audio_weights": weights,
               "lyrics_model": "matched_tfidf_style_lr", "classifiers": args.classifiers,
               "n_boot": args.n_boot, "seed": C.SEED, "vggish": bool(args.vggish_model)},
              open(OUT / "run_info.json", "w"), indent=1)
    cols = ["input", "classifier", "val_macro_F1", "val_MAP", "macro_F1", "macro_F1_lo", "macro_F1_hi",
            "MAP", "MAP_lo", "MAP_hi", "P@10", "ROC-AUC"]
    t = summ[cols].round(3)
    md = ["# Audio subset: audio-only vs audio+lyrics, two classifiers (TEST, scored once)", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
    (OUT / "summary_test.md").write_text("\n".join(md) + "\n")
    log("\n" + "\n".join(md) + f"\n\nSaved to {OUT}")


if __name__ == "__main__":
    main()
