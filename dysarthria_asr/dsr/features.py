"""Acoustic and prosodic features (Stage 2 of the pipeline).
Mel-spectrograms feed the ASR model; prosodic descriptors characterise severity and
let the feedback loop track how a patient's speech changes over time."""
from __future__ import annotations
import numpy as np, librosa
from .config import SAMPLE_RATE

def preprocess(y: np.ndarray, top_db: int = 30) -> np.ndarray:
    """Peak-normalise (compensates hypophonia) and trim leading/trailing silence."""
    if len(y) == 0: return y
    y = y / (np.abs(y).max() + 1e-8)
    yt, _ = librosa.effects.trim(y, top_db=top_db)
    return yt if len(yt) else y

def mel_spectrogram(y, n_mels=80, sr=SAMPLE_RATE):
    m = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=400, hop_length=160, n_mels=n_mels)
    return librosa.power_to_db(m, ref=np.max)

def prosodic_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    """Loudness, pitch variability (monotone speech), jitter/shimmer approximations,
    speaking-rate proxy and pause ratio. Praat/openSMILE can replace these if installed."""
    y_raw = y
    rms = librosa.feature.rms(y=y_raw, frame_length=400, hop_length=160)[0]
    f0, voiced, _ = librosa.pyin(y_raw, fmin=60, fmax=400, sr=sr, frame_length=1024)
    f0v = f0[~np.isnan(f0)]
    if len(f0v) > 2:
        periods = 1.0 / f0v
        jitter = float(np.mean(np.abs(np.diff(periods))) / np.mean(periods))
        f0_mean, f0_std = float(f0v.mean()), float(f0v.std())
    else:
        jitter = f0_mean = f0_std = 0.0
    r = rms[rms > 0.1 * rms.max()] if rms.max() > 0 else rms
    shimmer = float(np.mean(np.abs(np.diff(r))) / (np.mean(r) + 1e-8)) if len(r) > 1 else 0.0
    onsets = librosa.onset.onset_detect(y=y_raw, sr=sr, hop_length=160)
    dur = len(y_raw) / sr
    return dict(duration=dur, rms_mean=float(rms.mean()), rms_db=float(20 * np.log10(rms.mean() + 1e-8)),
                f0_mean=f0_mean, f0_std=f0_std, voiced_ratio=float(np.mean(voiced)) if len(voiced) else 0.0,
                jitter=jitter, shimmer=shimmer, rate_onsets_per_s=len(onsets) / max(dur, 1e-3),
                pause_ratio=float(np.mean(rms < 0.1 * rms.max())) if rms.max() > 0 else 1.0)

def opensmile_features(path: str):
    """Optional eGeMAPS functionals via openSMILE (pip install opensmile)."""
    import opensmile
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    return smile.process_file(path).iloc[0].to_dict()

def praat_voice_report(path: str):
    """Optional Praat jitter/shimmer/HNR via parselmouth (pip install praat-parselmouth)."""
    import parselmouth
    from parselmouth.praat import call
    s = parselmouth.Sound(path)
    pp = call(s, "To PointProcess (periodic, cc)", 75, 500)
    return dict(jitter_local=call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3),
                shimmer_local=call([s, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6),
                hnr=call(s.to_harmonicity(), "Get mean", 0, 0))

def estimate_severity_index(feat: dict) -> float:
    """Crude 0-1 severity proxy for drift tracking (higher = more impaired). Not a clinical score."""
    z = (min(1, feat["jitter"] * 20) + min(1, feat["shimmer"]) + min(1, feat["pause_ratio"] * 1.5)
         + (1 - min(1, feat["f0_std"] / 40)) + (1 - min(1, (feat["rms_db"] + 60) / 40))) / 5
    return float(np.clip(z, 0, 1))
