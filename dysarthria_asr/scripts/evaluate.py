"""Evaluate raw ASR vs ASR+correction, stratified by severity: python scripts/evaluate.py --manifest ... --adapter runs/asr_lora --lexicon runs/lexicon.json"""
from _common import *
from dsr.evaluate import evaluate, format_table
from dsr.correction import LexiconCorrector
p = base_parser(); p.add_argument("--adapter"); p.add_argument("--lexicon"); a = p.parse_args()
cfg = ASRConfig(base_model=a.model, strategy=a.strategy)
model, proc = load_model(a, cfg)
if a.adapter:
    from peft import PeftModel; model = PeftModel.from_pretrained(model, a.adapter)
_, test = rows_from(a); refs = [r["text"] for r in test]; sev = [r["severity"] for r in test]
raw = A.transcribe(model, proc, [D.get_audio(r) for r in test], use_generate=not a.offline)
print("RAW ASR\n", format_table(evaluate(refs, raw, sev)))
if a.lexicon:
    c = LexiconCorrector.load(a.lexicon); print("\nASR + CORRECTION\n", format_table(evaluate(refs, [c.correct(h) for h in raw], sev)))
