"""Evaluate VGGish and audio–lyrics score fusion on the fixed train/validation subset."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from run_experiments import C, load_data, matched_lyrics_features, metadata
from src.audio_features import decode_audio, find_clip, fixed_subset
from src.evaluate import annotation_metrics, retrieval_metrics, tune_thresholds
from src.experiment_utils import fit_lr, report_model, sha256, subset_split, write_json

MODEL_SOURCE = "https://www.kaggle.com/models/google/vggish/tensorFlow2/vggish/1"
MODEL_SHA256 = {
    "saved_model.pb": "5a36b4377743622b215cc994ac62f75fb95875da3998036ae25c08ecffd0523b",
    "variables/variables.data-00000-of-00001": "d1b7bbae72c12c99e3a96bbde66d1a6c4b0b4d4019a13da87fea9c425e086ca3",
    "variables/variables.index": "f175cea799fb8694a8019d50422995a90106d2790591323fbbdbda32b5bb9303",
}
SAMPLE_RATE = 16000
EXCERPTS = 6
DIMENSIONS = 128
WEIGHTS = np.arange(11) / 10


def embed_clip(model, path):
    waveform = decode_audio(path, sample_rate=SAMPLE_RATE)
    # Pool six evenly spaced one-second excerpts, retaining the start and end.
    starts = np.linspace(0, len(waveform) - SAMPLE_RATE, EXCERPTS, dtype=int)
    vectors = np.concatenate([model(waveform[start:start + SAMPLE_RATE]).numpy() for start in starts])
    embedding = vectors.mean(axis=0)
    if embedding.shape != (DIMENSIONS,) or not np.isfinite(embedding).all():
        raise ValueError(f"Invalid VGGish embedding for {path.name}")
    return embedding


def verify_model(model_dir):
    for name, digest in MODEL_SHA256.items():
        path = model_dir / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"{name} does not match Google's VGGish v1 SavedModel")


def embed_songs(args, ids, checksums):
    import tensorflow as tf

    cache_key = hashlib.sha256(json.dumps({
        "model_files": MODEL_SHA256, "sample_rate": SAMPLE_RATE, "excerpts": EXCERPTS,
        "clip_checksums": sha256(args.clip_checksums),
    }, sort_keys=True).encode()).hexdigest()
    cache = args.output_dir / "embedding_cache" / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    model = None
    embeddings = []
    for sid in ids:
        path = cache / f"{sid}.npy"
        if path.is_file():
            embedding = np.load(path, allow_pickle=False)
        else:
            clip = find_clip(args.audio_dir, sid)
            if clip is None:
                raise ValueError(f"Missing fixed-subset clip {sid}")
            if sha256(clip) != checksums.loc[sid, "sha256"]:
                raise ValueError(f"Clip checksum differs from the matched MFCC run for {sid}")
            if model is None:
                model = tf.saved_model.load(str(args.vggish_model))
            embedding = embed_clip(model, clip)
            stream = tempfile.NamedTemporaryFile(dir=cache, suffix=".npy", delete=False)
            temp = Path(stream.name)
            try:
                with stream:
                    np.save(stream, embedding, allow_pickle=False)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        if embedding.shape != (DIMENSIONS,) or not np.isfinite(embedding).all():
            raise ValueError(f"Invalid cached embedding for {sid}")
        embeddings.append(embedding)
        if len(embeddings) % 250 == 0:
            print(f"VGGish embeddings: {len(embeddings)}/{len(ids)}", flush=True)
    return np.stack(embeddings)


def sweep_weights(val, audio, lyrics):
    rows = []
    for weight in WEIGHTS:
        scores = weight * audio + (1 - weight) * lyrics
        thresholds = tune_thresholds(val.Y, scores)
        _, summary = annotation_metrics(val.Y, scores >= thresholds)
        ap = retrieval_metrics(val.Y, scores, val.ids, with_auc=False)["AP"]
        rows.append({"audio_weight": weight, "macro_F1": summary["macro_F1"], "MAP": np.nanmean(ap)})
    sweep = pd.DataFrame(rows)
    # Require both modalities in the fusion. Endpoints are reference models.
    best = sweep.iloc[1:-1].sort_values(["macro_F1", "MAP", "audio_weight"],
                                      ascending=[False, False, True]).iloc[0]
    return sweep, float(best.audio_weight)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vggish-model", required=True, type=Path, help="Google VGGish v1 SavedModel directory")
    ap.add_argument("--audio-dir", type=Path, default=C.M4A_DIR / "audios")
    ap.add_argument("--processed-dir", type=Path, default=C.PROCESSED_DIR)
    ap.add_argument("--splits-dir", type=Path, default=C.SPLITS_DIR)
    ap.add_argument("--baseline-dir", type=Path, default=C.ROOT / "results/Harish/audio")
    ap.add_argument("--output-dir", type=Path, default=C.ROOT / "results/Harish/audio_fusion")
    args = ap.parse_args()
    args.clip_checksums = args.baseline_dir / "clip_checksums.csv"
    baseline = json.loads((args.baseline_dir / "run_info.json").read_text())
    manifest_path = args.baseline_dir.parent / "audio_subset.csv"
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    frozen = pd.read_csv(args.splits_dir / "splits.csv", dtype=str, keep_default_na=False)
    if not manifest.equals(fixed_subset(frozen, 10000)) or sha256(manifest_path) != baseline["subset_sha256"]:
        raise ValueError("Audio fusion requires the same fixed manifest as the matched MFCC comparison")
    train_ids = manifest.loc[manifest.split == "train", "id"].tolist()
    val_ids = manifest.loc[manifest.split == "val", "id"].tolist()
    ids = train_ids + val_ids
    checksums = pd.read_csv(args.clip_checksums, dtype=str).set_index("id")
    if not checksums.index.is_unique or not set(ids).issubset(checksums.index):
        raise ValueError("The matched train/validation subset requires one original checksum per clip")
    verify_model(args.vggish_model)

    train, val, categories = load_data(args)
    train, val = subset_split(train, train_ids), subset_split(val, val_ids)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    lyrics_name = baseline["lyrics_model"]
    lyrics_t0 = time.perf_counter()
    train_lyrics, val_lyrics = matched_lyrics_features(train, val)[lyrics_name]
    lyrics = fit_lr(train_lyrics, train.Y).predict_proba(val_lyrics)
    lyrics_rows, _ = report_model(out, lyrics_name, val, lyrics, categories, time.perf_counter() - lyrics_t0)
    print(f"Scored matched lyrics reference ({lyrics_name})", flush=True)

    vectors = embed_songs(args, ids, checksums)
    scaler = StandardScaler()
    train_audio = scaler.fit_transform(vectors[:len(train_ids)])
    val_audio = scaler.transform(vectors[len(train_ids):])
    audio_t0 = time.perf_counter()
    audio = fit_lr(train_audio, train.Y).predict_proba(val_audio)
    audio_rows, _ = report_model(out, "audio_vggish_lr", val, audio, categories, time.perf_counter() - audio_t0)

    sweep, weight = sweep_weights(val, audio, lyrics)
    sweep.to_csv(out / "weight_sweep_val.csv", index=False)
    fused = weight * audio + (1 - weight) * lyrics
    fusion_name = "vggish_lyrics_fusion"
    fusion_rows, _ = report_model(out, fusion_name, val, fused, categories)
    summary = pd.DataFrame(lyrics_rows + audio_rows + fusion_rows)
    summary.to_csv(out / "summary_val.csv", index=False)

    comparison = pd.read_csv(out / f"{fusion_name}_tuned_on_val_per_category.csv").set_index("category")
    reference = pd.read_csv(out / f"{lyrics_name}_tuned_on_val_per_category.csv").set_index("category")
    gains = comparison[["n_tags"]].copy()
    for metric in ("macro_F1", "MAP", "ROC-AUC", "P@10"):
        gains[f"lyrics_{metric}"] = reference[metric]
        gains[f"fusion_{metric}"] = comparison[metric]
        gains[f"gain_{metric}"] = comparison[metric] - reference[metric]
    gains.to_csv(out / "category_gains_val.csv")
    write_json(out / "run_info.json", {**metadata(args, train, val),
        "subset_sha256": sha256(manifest_path), "clip_checksums_sha256": sha256(args.clip_checksums),
        "encoder": MODEL_SOURCE, "encoder_files_sha256": MODEL_SHA256,
        "sample_rate": SAMPLE_RATE, "excerpts_per_song": EXCERPTS, "embedding_dims": DIMENSIONS,
        "tensorflow": importlib.metadata.version("tensorflow"),
        "lyrics_model": lyrics_name, "fusion_model": fusion_name, "audio_weight": weight,
        "weight_selection": "Validation macro-F1, then MAP, then smaller audio weight. Interior weights only.",
    })
    print(summary[["model", "thresholds", "macro_F1", "MAP", "ROC-AUC"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
