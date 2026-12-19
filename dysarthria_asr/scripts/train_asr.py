"""Fine-tune the acoustic model. Example (Colab GPU):
   python scripts/train_asr.py --manifest data/torgo.jsonl --strategy lora --epochs 5"""
from _common import *
from dsr.evaluate import evaluate
a = base_parser().parse_args()
cfg = ASRConfig(base_model=a.model, strategy=a.strategy, epochs=a.epochs, lr=a.lr)
model, proc = load_model(a, cfg); model = A.apply_strategy(model, cfg)
tr, tot = A.count_params(model); print(f"trainable {tr:,} / {tot:,} ({100*tr/tot:.2f}%)")
train_rows, test_rows = rows_from(a)
A.train(model, proc, train_rows, cfg)
hyps = A.transcribe(model, proc, [D.get_audio(r) for r in test_rows], use_generate=not a.offline)
res = evaluate([r["text"] for r in test_rows], hyps, [r["severity"] for r in test_rows])
os.makedirs(a.out, exist_ok=True); json.dump(res, open(f"{a.out}/asr_{a.strategy}.json", "w"), indent=2)
A.save_adapter(model, f"{a.out}/asr_{a.strategy}"); print(json.dumps(res["overall"], indent=2))
