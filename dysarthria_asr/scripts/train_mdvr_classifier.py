"""Exploratory MDVR-KCL Parkinson's-vs-healthy voice classifier.

This is NOT an ASR fine-tuner and NOT a clinical diagnostic model.
The split is grouped by participant so recordings from one speaker cannot
appear in both train and test sets.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import librosa
import numpy as np
import soundfile as sf
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FILENAME = re.compile(
    r"^(ID\d{2})_(pd|hc)_(\d+)_(\d+)_(\d+)$",
    re.IGNORECASE
)


def parse_recording(path: Path):
    match = FILENAME.match(path.stem)
    if not match:
        return None
    subject, label, *_ = match.groups()
    return subject.upper(), label.lower()


def extract_features(path: Path, sr: int = 16000):
    y, _ = librosa.load(path, sr=sr, mono=True)
    if y.size < sr // 2:
        raise ValueError(f"Recording is too short: {path.name}")
    y = y.astype(np.float32)
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y / peak

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, n_fft=1024, hop_length=256)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    rms = librosa.feature.rms(y=y)[0]
    f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr)
    f0 = f0[np.isfinite(f0)]

    feats = []
    feats.extend(np.mean(mfcc, axis=1).tolist())
    feats.extend(np.std(mfcc, axis=1).tolist())
    for series in (centroid, bandwidth, rolloff, zcr, rms):
        feats.extend([float(np.mean(series)), float(np.std(series))])
    feats.extend([
        float(np.median(f0)) if f0.size else 0.0,
        float(np.std(f0)) if f0.size else 0.0,
        float(np.mean((f0 > 65) & (f0 < 400))) if f0.size else 0.0,
        float(len(y) / sr),
    ])
    return np.asarray(feats, dtype=np.float32)


def load_dataset(root: Path):
    paths = sorted(root.rglob("*.wav"))
    rows, skipped = [], []
    for path in paths:
        meta = parse_recording(path)
        if meta is None:
            skipped.append(path.name)
            continue
        subject, label = meta
        try:
            x = extract_features(path)
        except Exception as exc:
            print(f"Skipping {path.name}: {exc}")
            continue
        rows.append((x, label, subject, path.name))

    if not rows:
        raise SystemExit(
            "No labelled WAV files found. Expected filenames like "
            "ID01_pd_1_0_0.wav or ID02_hc_1_0_0.wav. "
            "Check the extracted dataset folder and filename format."
        )
    if skipped:
        print(f"Skipped {len(skipped)} WAV files with unrecognised filenames.")
        print("Examples:", ", ".join(skipped[:8]))
    labels = {r[1] for r in rows}
    if labels != {"pd", "hc"}:
        raise SystemExit(f"Need both 'pd' and 'hc' labels; found: {sorted(labels)}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Folder containing extracted MDVR-KCL WAV files")
    parser.add_argument("--out", default="runs/mdvr_kcl")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.data)
    if not root.exists():
        raise SystemExit(f"Dataset folder does not exist: {root}")
    rows = load_dataset(root)
    X = np.vstack([r[0] for r in rows])
    y = np.asarray([r[1] for r in rows])
    groups = np.asarray([r[2] for r in rows])
    files = [r[3] for r in rows]

    # Repeated attempts ensure both labels occur in the participant-held-out test set.
    splitter = None
    for seed in range(args.seed, args.seed + 200):
        candidate = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=seed)
        train_idx, test_idx = next(candidate.split(X, y, groups))
        if len(set(y[train_idx])) == 2 and len(set(y[test_idx])) == 2:
            splitter = (train_idx, test_idx, seed)
            break
    if splitter is None:
        raise SystemExit("Could not create a participant-independent split containing both classes.")
    train_idx, test_idx, used_seed = splitter

    model = Pipeline([
        ("scale", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=1.0, gamma="scale",
                    class_weight="balanced", probability=True,
                    random_state=args.seed))
    ])
    model.fit(X[train_idx], y[train_idx])
    pred = model.predict(X[test_idx])
    prob = model.predict_proba(X[test_idx])[:, list(model.classes_).index("pd")]

    metrics = {
        "task": "exploratory Parkinson's-vs-healthy voice classification",
        "model": "StandardScaler + RBF SVC",
        "n_recordings": int(len(rows)),
        "n_subjects": int(len(set(groups))),
        "train_recordings": int(len(train_idx)),
        "test_recordings": int(len(test_idx)),
        "train_subjects": sorted(set(groups[train_idx])),
        "test_subjects": sorted(set(groups[test_idx])),
        "split_seed": int(used_seed),
        "accuracy": float(accuracy_score(y[test_idx], pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y[test_idx], pred)),
        "roc_auc": float(roc_auc_score((y[test_idx] == "pd").astype(int), prob)),
        "confusion_matrix_labels_hc_pd": confusion_matrix(y[test_idx], pred, labels=["hc", "pd"]).tolist(),
        "classification_report": classification_report(y[test_idx], pred, output_dict=True, zero_division=0),
        "limitations": [
            "Small cohort; results are exploratory and may have high uncertainty.",
            "Participant-level holdout reduces speaker leakage but does not establish external generalisation.",
            "Spontaneous dialogue recordings may contain interviewer speech or overlap.",
            "This model is not a dysarthria recogniser, ASR model, clinical severity score, or diagnostic tool."
        ]
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_version": "mdvr_mfcc_prosody_v1"}, out / "mdvr_voice_classifier.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    predictions = [
        {"file": files[i], "subject": groups[i], "actual": y[i], "predicted": p}
        for i, p in zip(test_idx, pred)
    ]
    (out / "test_predictions.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in (
        "n_recordings", "n_subjects", "train_recordings", "test_recordings",
        "accuracy", "balanced_accuracy", "roc_auc"
    )}, indent=2))
    print(f"Saved model and evaluation to: {out.resolve()}")


if __name__ == "__main__":
    main()
