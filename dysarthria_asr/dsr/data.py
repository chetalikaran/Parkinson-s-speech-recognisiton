"""Data loading: TORGO / UA-Speech manifests, severity bands, synthetic data."""
from __future__ import annotations
import json, os, re, random
from dataclasses import dataclass
from typing import Optional
import numpy as np
import soundfile as sf
import librosa
from .config import SAMPLE_RATE

# TORGO speaker severity (Rudzicz et al., 2012). M05 is moderate-to-severe.
TORGO_SEVERITY = {"F01": "severe", "F03": "mild", "F04": "mild", "M01": "severe",
                  "M02": "severe", "M03": "mild", "M04": "severe", "M05": "moderate"}

def severity_from_intelligibility(pct: float) -> str:
    """UA-Speech style rule from speaker intelligibility (%). Verify against the dataset docs."""
    return "mild" if pct >= 75 else "moderate" if pct >= 25 else "severe"

def normalize_text(t: str) -> str:
    return re.sub(r"[^a-z0-9' ]+", " ", t.lower()).strip().replace("  ", " ")

def write_manifest(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

def read_manifest(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]

def build_torgo_manifest(root: str, out: str, mic: str = "wav_headMic"):
    """TORGO layout: <root>/<speaker>/Session<k>/{wav_headMic,prompts}/<id>.{wav,txt}.
    Prompts that are image descriptions ('[image]') or instructions ('say ...') are skipped."""
    rows = []
    for spk in sorted(os.listdir(root)):
        sdir = os.path.join(root, spk)
        if spk not in TORGO_SEVERITY or not os.path.isdir(sdir):
            continue
        for sess in sorted(os.listdir(sdir)):
            wdir, pdir = (os.path.join(sdir, sess, mic), os.path.join(sdir, sess, "prompts"))
            if not os.path.isdir(wdir) or not os.path.isdir(pdir):
                continue
            for w in sorted(os.listdir(wdir)):
                p = os.path.join(pdir, w.replace(".wav", ".txt"))
                if not w.endswith(".wav") or not os.path.exists(p):
                    continue
                text = open(p, errors="ignore").read().strip()
                if "[" in text or text.lower().startswith("say"):
                    continue
                rows.append(dict(audio=os.path.join(wdir, w), text=normalize_text(text),
                                 speaker=spk, severity=TORGO_SEVERITY[spk]))
    write_manifest(rows, out)
    return rows

def build_uaspeech_manifest(root: str, word_map_json: str, speaker_intelligibility_json: str, out: str):
    """UA-Speech files look like F02_B1_UW1_M3.wav. Supply two small JSON files:
    word_map: {"UW1": "algorithm", "D0": "zero", ...}; intelligibility: {"F02": 29, ...} (percent)."""
    wm = json.load(open(word_map_json)); intel = json.load(open(speaker_intelligibility_json))
    rows = []
    for dp, _, files in os.walk(root):
        for f in sorted(files):
            if not f.endswith(".wav"):
                continue
            parts = f[:-4].split("_")
            if len(parts) < 4 or parts[2] not in wm or parts[0] not in intel:
                continue
            rows.append(dict(audio=os.path.join(dp, f), text=wm[parts[2]], speaker=parts[0],
                             severity=severity_from_intelligibility(intel[parts[0]])))
    write_manifest(rows, out)
    return rows

def split_by_speaker_utterance(rows, test_frac=0.2, seed=0):
    """Hold out whole utterance texts per speaker so test words are unseen in training."""
    rng = random.Random(seed)
    texts = sorted({r["text"] for r in rows}); rng.shuffle(texts)
    test_t = set(texts[: max(1, int(len(texts) * test_frac))])
    return [r for r in rows if r["text"] not in test_t], [r for r in rows if r["text"] in test_t]

def load_audio(path: str) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if sr != SAMPLE_RATE: y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    return y

# ---------------- synthetic data (offline tests / demo without a dataset) ----------------
SYN_VOCAB = "abcdefghijklmnopqrstuvwxyz '"
SYN_SENTENCES = ["i need some water", "please call my daughter", "turn on the light", "open the door",
                 "i am feeling tired", "what time is it", "help me please", "i want to go outside",
                 "play some music", "thank you very much", "i need my medicine", "call the doctor"]

def synth_audio(text: str, severity: str = "mild", seed: Optional[int] = None) -> np.ndarray:
    """Each character -> a tone (deterministic frequency). Severity slows and jitters the
    speech, lowers loudness and adds noise, mimicking Parkinsonian hypophonia/rate changes."""
    rng = np.random.default_rng(seed)
    s = {"none": (0.06, 0.0, 1.0, 0.0), "mild": (0.08, 0.1, 0.8, 0.01),
         "moderate": (0.11, 0.25, 0.55, 0.03), "severe": (0.15, 0.4, 0.35, 0.06)}[severity]
    dur, jit, amp, noise = s
    out = []
    for ch in text:
        f = 200 + 40 * SYN_VOCAB.index(ch) if ch in SYN_VOCAB else 200
        d = max(0.03, dur * (1 + rng.normal(0, jit)))
        t = np.arange(int(d * SAMPLE_RATE)) / SAMPLE_RATE
        f *= 1 + rng.normal(0, jit * 0.05)
        out.append(amp * np.sin(2 * np.pi * f * t) * np.hanning(len(t)))
    y = np.concatenate(out + [np.zeros(int(0.1 * SAMPLE_RATE))])
    return (y + rng.normal(0, noise, len(y))).astype(np.float32)

def make_synthetic_rows(n=100, severity="mild", seed=0, speaker="SYN01"):
    rng = random.Random(seed)
    return [dict(audio=None, text=rng.choice(SYN_SENTENCES), speaker=speaker, severity=severity,
                 seed=rng.randrange(10**9)) for _ in range(n)]

def get_audio(row) -> np.ndarray:
    return synth_audio(row["text"], row["severity"], row.get("seed")) if row.get("audio") is None \
        else load_audio(row["audio"])

class CharTokenizer:
    """Tiny tokenizer so the whole pipeline can run offline with a small random-init Whisper."""
    pad_token_id, bos_token_id, eos_token_id = 0, 1, 2
    def __init__(self): self.vocab = ["<pad>", "<bos>", "<eos>"] + list(SYN_VOCAB)
    def __len__(self): return len(self.vocab)
    def encode(self, t): return [1] + [self.vocab.index(c) for c in t if c in SYN_VOCAB] + [2]
    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.vocab[i] for i in ids if i > 2 or not skip_special_tokens)
    def batch_decode(self, b, skip_special_tokens=True): return [self.decode(x) for x in b]
