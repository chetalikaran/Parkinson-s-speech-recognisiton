"""Research-gap 2: does the feedback loop track progressive severity?
Simulates a patient whose speech worsens over 'months' (mild -> moderate -> severe). Compares
(a) a frozen model adapted once at the start with (b) the adaptive model with the correction loop.
Offline mode uses synthetic audio, so it validates the mechanism, NOT clinical performance."""
from _common import *
import copy, csv
from dsr.config import FeedbackConfig
from dsr.correction import LexiconCorrector
from dsr.evaluate import wer
from dsr.pipeline import DSRPipeline
p = base_parser(); p.add_argument("--per_stage", type=int, default=24); a = p.parse_args()
cfg = ASRConfig(base_model=a.model, strategy="lora", epochs=a.epochs, lr=a.lr, batch_size=8)
base, proc = load_model(a, cfg)
stages = ["mild", "moderate", "severe"]
init = D.make_synthetic_rows(a.n_train, "mild", 1)
def build():
    m = A.apply_strategy(copy.deepcopy(base), cfg); A.train(m, proc, init, cfg, log=lambda *_: None); return m
frozen, adaptive = build(), build()
fb = FeedbackConfig(store_path=f"{a.out}/drift_corrections.jsonl", min_new_corrections=a.per_stage // 2, adapt_epochs=a.epochs, drift_window=8)
os.makedirs(a.out, exist_ok=True); open(fb.store_path, "w").close()
corr = LexiconCorrector().fit_text(D.SYN_SENTENCES)
pipe = DSRPipeline(adaptive, proc, corr, cfg, fb, use_generate=False); pipe.replay = init
results = []
for si, sev in enumerate(stages):
    rows = D.make_synthetic_rows(a.per_stage, sev, 100 + si)
    test = D.make_synthetic_rows(a.n_test, sev, 900 + si)
    for r in rows:                                  # live use + patient corrections
        au = D.get_audio(r); res = pipe.recognise(au); pipe.submit_correction(au, res, r["text"]); pipe.maybe_adapt(log=lambda *_: None)
    for name, m in [("frozen", frozen), ("adaptive", pipe.model)]:
        h = A.transcribe(m, proc, [D.get_audio(t) for t in test], use_generate=False)
        results.append(dict(stage=sev, model=name, wer=round(wer([t["text"] for t in test], h), 4))); print(results[-1])
with open(f"{a.out}/drift.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=results[0].keys()); w.writeheader(); w.writerows(results)
