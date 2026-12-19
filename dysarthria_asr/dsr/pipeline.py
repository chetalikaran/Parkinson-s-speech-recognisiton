"""End-to-end pipeline: audio -> features -> ASR -> NLP correction -> interface, with feedback hooks."""
from __future__ import annotations
from .features import preprocess, prosodic_features, estimate_severity_index
from . import asr as A
from .feedback import CorrectionStore, DriftMonitor, AdaptationManager
from .config import FeedbackConfig, ASRConfig

class DSRPipeline:
    def __init__(self, model, proc, corrector, asr_cfg=ASRConfig(), fb_cfg=FeedbackConfig(), use_generate=True):
        self.model, self.proc, self.corrector, self.asr_cfg = model, proc, corrector, asr_cfg
        self.use_generate = use_generate
        self.store = CorrectionStore(fb_cfg); self.monitor = DriftMonitor(fb_cfg.drift_window, fb_cfg.drift_threshold)
        self.manager = AdaptationManager(fb_cfg, self.store, self.monitor); self.replay = []

    def recognise(self, audio):
        raw = A.transcribe(self.model, self.proc, [audio], use_generate=self.use_generate)[0]
        final = self.corrector.correct(raw) if self.corrector else raw
        try: sev = estimate_severity_index(prosodic_features(preprocess(audio)))
        except Exception: sev = None
        return dict(raw=raw, corrected=final, severity_index=sev)

    def submit_correction(self, audio, result, patient_text):
        self.monitor.update(patient_text.lower().strip(), result["corrected"], result.get("severity_index"))
        return self.store.add(audio, result["raw"], result["corrected"], patient_text, result.get("severity_index"))

    def maybe_adapt(self, log=print):
        if self.manager.should_adapt():
            return self.manager.adapt(self.model, self.proc, self.asr_cfg, self.corrector, self.replay, log=log)
        return None
