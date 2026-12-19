"""Personalisation & feedback loop (Stage 5): store corrections, detect drift, re-adapt.
Mirrors the correction-driven loop of Huber et al. (2026) and the self-training cycle of Wang et al. (2025)."""
from __future__ import annotations
import json, os, time, random, collections
import numpy as np, soundfile as sf
from .config import FeedbackConfig, SAMPLE_RATE
from .evaluate import wer

class CorrectionStore:
    def __init__(self, cfg: FeedbackConfig = FeedbackConfig()):
        self.cfg = cfg; self.audio_dir = os.path.join(os.path.dirname(cfg.store_path) or ".", "audio")
        os.makedirs(self.audio_dir, exist_ok=True)
        self.rows = [json.loads(l) for l in open(cfg.store_path)] if os.path.exists(cfg.store_path) else []

    def add(self, audio, raw_hyp, final_hyp, corrected, severity_index=None, speaker="patient"):
        """corrected = text confirmed/typed by the patient or caregiver (the supervised label)."""
        ts = time.time(); path = os.path.join(self.audio_dir, f"{int(ts*1000)}_{len(self.rows)}.wav")
        sf.write(path, audio, SAMPLE_RATE)
        row = dict(ts=ts, audio=path, text=corrected.lower().strip(), raw_hyp=raw_hyp, final_hyp=final_hyp,
                   severity_index=severity_index, speaker=speaker, severity="patient", used=False)
        self.rows.append(row)
        with open(self.cfg.store_path, "a") as f: f.write(json.dumps(row) + "\n")
        return row

    def pending(self): return [r for r in self.rows if not r["used"]]
    def mark_used(self):
        for r in self.rows: r["used"] = True
        with open(self.cfg.store_path, "w") as f:
            for r in self.rows: f.write(json.dumps(r) + "\n")

class DriftMonitor:
    """Tracks rolling WER of the live system against patient corrections, and the severity index trend.
    A relative WER rise above the baseline window flags that the speech has drifted from what the
    model was last adapted to (progressive dysarthria)."""
    def __init__(self, window=30, threshold=0.10):
        self.window, self.threshold = window, threshold
        self.wers = collections.deque(maxlen=window); self.sev = collections.deque(maxlen=window)
        self.baseline = None
    def update(self, ref, hyp, severity_index=None):
        self.wers.append(wer([ref], [hyp])); 
        if severity_index is not None: self.sev.append(severity_index)
    @property
    def rolling_wer(self): return float(np.mean(self.wers)) if self.wers else None
    def set_baseline(self): self.baseline = self.rolling_wer
    def drifted(self):
        if self.baseline is None or len(self.wers) < self.window // 2: return False
        return self.rolling_wer > self.baseline * (1 + self.threshold) + 1e-9
    def severity_trend(self):
        if len(self.sev) < 4: return 0.0
        y = np.array(self.sev); return float(np.polyfit(np.arange(len(y)), y, 1)[0])

class AdaptationManager:
    def __init__(self, cfg: FeedbackConfig, store: CorrectionStore, monitor: DriftMonitor):
        self.cfg, self.store, self.monitor = cfg, store, monitor; self.history = []
    def should_adapt(self):
        n = len(self.store.pending())
        return n >= self.cfg.min_new_corrections or (n >= self.cfg.min_new_corrections // 2 and self.monitor.drifted())

    def adapt(self, asr_model, proc, asr_cfg, corrector, replay_rows=(), asr_train=None, log=print):
        """Fine-tune on new corrections + replayed older data (limits catastrophic forgetting),
        then refresh the correction layer with the new (hypothesis, correction) pairs."""
        from . import asr as A
        new = self.store.pending(); old = list(replay_rows)
        k = int(len(new) * self.cfg.replay_ratio / max(1e-9, 1 - self.cfg.replay_ratio))
        mix = new + random.sample(old, min(k, len(old)))
        (asr_train or A.train)(asr_model, proc, mix, asr_cfg, epochs=self.cfg.adapt_epochs, lr=asr_cfg.lr * 0.5, log=log)
        corrector.fit_pairs([(r["raw_hyp"], r["text"]) for r in new]) if hasattr(corrector, "fit_pairs") \
            else corrector.fit([(r["raw_hyp"], r["text"]) for r in new], epochs=self.cfg.adapt_epochs, log=log)
        self.store.mark_used(); self.monitor.set_baseline()
        self.history.append(dict(ts=time.time(), n_new=len(new), n_replay=len(mix) - len(new)))
        return self.history[-1]
