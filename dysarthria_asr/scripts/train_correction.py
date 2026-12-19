"""Train the NLP correction layer on (ASR hypothesis -> reference) pairs produced by the acoustic model.
   --kind t5 (FLAN-T5 + LoRA, GPU) or --kind lexicon (lightweight, CPU)"""
from _common import *
from dsr.correction import T5Corrector, LexiconCorrector, build_pairs
from dsr.config import CorrectionConfig
p = base_parser(); p.add_argument("--kind", default="lexicon", choices=["t5", "lexicon"])
p.add_argument("--asr_adapter", help="optional trained ASR adapter dir")
a = p.parse_args()
cfg = ASRConfig(base_model=a.model, strategy=a.strategy)
model, proc = load_model(a, cfg); model = A.apply_strategy(model, cfg)
train_rows, test_rows = rows_from(a)
pairs = build_pairs(lambda x: A.transcribe(model, proc, x, use_generate=not a.offline), train_rows)
os.makedirs(a.out, exist_ok=True)
if a.kind == "lexicon":
    c = LexiconCorrector().fit_text([r["text"] for r in train_rows]).fit_pairs(pairs); c.save(f"{a.out}/lexicon.json")
else:
    c = T5Corrector(CorrectionConfig()); c.fit(pairs); c.model.save_pretrained(f"{a.out}/t5_lora")
print("saved correction layer to", a.out)
