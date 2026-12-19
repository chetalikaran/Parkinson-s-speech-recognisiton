"""Evaluation: WER/CER, severity-stratified reporting, and semantic-fidelity metrics (Zheng et al., 2026)."""
from __future__ import annotations
import collections, re
import numpy as np, jiwer

STOP = set("a an the i me my to of in on is am are it please and".split())

def wer(refs, hyps):
    return jiwer.wer(list(refs), [h if h.strip() else "<empty>" for h in hyps])

def cer(refs, hyps):
    return jiwer.cer(list(refs), [h if h.strip() else "<empty>" for h in hyps])

class SemanticScorer:
    """Cosine similarity of sentence embeddings (all-MiniLM-L6-v2 if available).
    Falls back to hashed character n-gram vectors when the model cannot be downloaded."""
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = None
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
        except Exception:
            self.model = None
    @property
    def backend(self): return "sbert" if self.model else "char-ngram"
    def _ngram_vec(self, t, dim=2048):
        v = np.zeros(dim); t = f" {t.lower()} "
        for n in (2, 3):
            for i in range(len(t) - n + 1): v[hash(t[i:i + n]) % dim] += 1
        return v
    def embed(self, texts):
        if self.model: return np.asarray(self.model.encode(list(texts), normalize_embeddings=True))
        m = np.stack([self._ngram_vec(t) for t in texts]); return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)
    def score(self, refs, hyps):
        a, b = self.embed(refs), self.embed(hyps); return float(np.mean((a * b).sum(1)))

def intent_f1(refs, hyps):
    """Content-word F1: did the transcript keep the words that carry the patient's request?"""
    f = []
    for r, h in zip(refs, hyps):
        R = set(re.findall(r"[a-z']+", r.lower())) - STOP; H = set(re.findall(r"[a-z']+", h.lower())) - STOP
        if not R: continue
        tp = len(R & H); p = tp / len(H) if H else 0; rc = tp / len(R)
        f.append(0 if tp == 0 else 2 * p * rc / (p + rc))
    return float(np.mean(f)) if f else 0.0

def evaluate(refs, hyps, severities=None, scorer: SemanticScorer | None = None):
    scorer = scorer or SemanticScorer()
    def block(r, h):
        return dict(n=len(r), wer=wer(r, h), cer=cer(r, h), semantic=scorer.score(r, h), intent_f1=intent_f1(r, h))
    res = {"overall": block(refs, hyps), "semantic_backend": scorer.backend}
    if severities:
        g = collections.defaultdict(lambda: ([], []))
        for r, h, s in zip(refs, hyps, severities): g[s][0].append(r); g[s][1].append(h)
        res["by_severity"] = {s: block(*v) for s, v in g.items()}
    return res

def format_table(res):
    lines = ["| Group | N | WER | CER | Semantic | Intent-F1 |", "|---|---|---|---|---|---|"]
    items = [("overall", res["overall"])] + list(res.get("by_severity", {}).items())
    for k, v in items:
        lines.append(f"| {k} | {v['n']} | {v['wer']:.3f} | {v['cer']:.3f} | {v['semantic']:.3f} | {v['intent_f1']:.3f} |")
    return "\n".join(lines)
