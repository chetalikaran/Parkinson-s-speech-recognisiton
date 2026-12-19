"""NLP correction layer (Stage 4). Two interchangeable correctors:
 * T5Corrector      - FLAN-T5 + LoRA, trained on (ASR hypothesis -> reference) pairs (La Quatra et al., 2025)
 * LexiconCorrector - lightweight n-gram + edit-distance corrector, needs no model download; used as
                      the always-available fallback and for on-device use. It learns from patient corrections."""
from __future__ import annotations
import json, re, difflib, collections
from .config import CorrectionConfig

class LexiconCorrector:
    """Learns a vocabulary, bigram language model and a confusion memory from reference texts and
    from past (hypothesis, correction) pairs. Each hypothesis word is replaced by the best candidate
    scored by string similarity x context probability; whole-phrase corrections seen before are reused."""
    def __init__(self, min_sim=0.6):
        self.uni = collections.Counter(); self.bi = collections.Counter()
        self.confusions = collections.defaultdict(collections.Counter)
        self.phrases = {}; self.min_sim = min_sim

    @staticmethod
    def _tok(t): return re.findall(r"[a-z0-9']+", t.lower())

    def fit_text(self, sentences):
        for s in sentences:
            w = ["<s>"] + self._tok(s) + ["</s>"]
            self.uni.update(w); self.bi.update(zip(w, w[1:]))
        return self

    def fit_pairs(self, pairs):
        """pairs: iterable of (hypothesis, reference)."""
        for hyp, ref in pairs:
            self.fit_text([ref]); self.phrases[" ".join(self._tok(hyp))] = " ".join(self._tok(ref))
            hw, rw = self._tok(hyp), self._tok(ref)
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, hw, rw).get_opcodes():
                if tag == "replace" and i2 - i1 == j2 - j1:
                    for a, b in zip(hw[i1:i2], rw[j1:j2]): self.confusions[a][b] += 1
        return self

    def _bigram(self, prev, w):
        return (self.bi[(prev, w)] + 0.1) / (self.uni[prev] + 0.1 * (len(self.uni) + 1))

    def correct(self, hyp: str) -> str:
        key = " ".join(self._tok(hyp))
        if key in self.phrases: return self.phrases[key]
        if not self.uni: return hyp
        out, prev = [], "<s>"
        for w in self._tok(hyp):
            cands = {w: 1.0 if self.uni[w] else 0.0}
            for c, n in self.confusions.get(w, {}).items(): cands[c] = max(cands.get(c, 0), 0.95)
            for c in difflib.get_close_matches(w, [v for v in self.uni if v not in ("<s>", "</s>")], n=5, cutoff=self.min_sim):
                cands[c] = max(cands.get(c, 0), difflib.SequenceMatcher(None, w, c).ratio())
            best = max(cands, key=lambda c: cands[c] * (self._bigram(prev, c) ** 0.5))
            out.append(best); prev = best
        return " ".join(out)

    def save(self, path):
        json.dump(dict(uni=self.uni, bi={f"{a}|{b}": n for (a, b), n in self.bi.items()},
                       conf={k: dict(v) for k, v in self.confusions.items()}, phrases=self.phrases), open(path, "w"))

    @classmethod
    def load(cls, path):
        d = json.load(open(path)); c = cls()
        c.uni = collections.Counter(d["uni"]); c.bi = collections.Counter({tuple(k.split("|")): v for k, v in d["bi"].items()})
        for k, v in d["conf"].items(): c.confusions[k] = collections.Counter(v)
        c.phrases = d["phrases"]; return c

PROMPT = "Correct this speech recognition output from a person with dysarthria: {}"

class T5Corrector:
    def __init__(self, cfg: CorrectionConfig = CorrectionConfig(), model=None, tok=None, device=None, use_lora=True):
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.cfg = cfg; self.torch = torch
        self.tok = tok or AutoTokenizer.from_pretrained(cfg.base_model)
        m = model or AutoModelForSeq2SeqLM.from_pretrained(cfg.base_model)
        if use_lora:
            from peft import LoraConfig, get_peft_model
            m = get_peft_model(m, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, target_modules=["q", "v"],
                                             task_type="SEQ_2_SEQ_LM"))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu"); self.model = m.to(self.device)

    def fit(self, pairs, epochs=None, lr=None, log=print):
        torch = self.torch; pairs = list(pairs)
        opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr or self.cfg.lr)
        self.model.train()
        for ep in range(epochs or self.cfg.epochs):
            import random; random.shuffle(pairs); tot = 0; nb = 0
            for i in range(0, len(pairs), self.cfg.batch_size):
                b = pairs[i:i + self.cfg.batch_size]
                x = self.tok([PROMPT.format(h) for h, _ in b], return_tensors="pt", padding=True, truncation=True, max_length=self.cfg.max_len).to(self.device)
                y = self.tok([r for _, r in b], return_tensors="pt", padding=True, truncation=True, max_length=self.cfg.max_len).input_ids.to(self.device)
                y[y == self.tok.pad_token_id] = -100
                loss = self.model(**x, labels=y).loss
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
            log(f"correction epoch {ep+1} loss {tot/max(nb,1):.4f}")
        self.model.eval()

    def correct(self, hyp: str) -> str:
        return self.correct_batch([hyp])[0]

    def correct_batch(self, hyps):
        torch = self.torch
        x = self.tok([PROMPT.format(h) for h in hyps], return_tensors="pt", padding=True, truncation=True, max_length=self.cfg.max_len).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**x, max_new_tokens=self.cfg.max_len, num_beams=4)
        return self.tok.batch_decode(out, skip_special_tokens=True)

def build_pairs(asr_fn, rows, n_best=1):
    """Run the acoustic model over training audio to produce realistic (hypothesis, reference) pairs."""
    from .data import get_audio
    hyps = asr_fn([get_audio(r) for r in rows])
    return [(h, r["text"]) for h, r in zip(hyps, rows)]
