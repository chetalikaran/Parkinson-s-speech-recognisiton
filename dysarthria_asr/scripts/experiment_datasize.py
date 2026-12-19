"""Research-gap 1: how do full FT / LoRA / AdaLoRA degrade as patient data shrinks?
Writes runs/datasize.csv with WER per (strategy, n_train)."""
from _common import *
import csv, copy
from dsr.evaluate import wer
p = base_parser(); p.add_argument("--sizes", type=int, nargs="+", default=[10, 25, 50, 100, 200]); a = p.parse_args()
train_all, test_rows = rows_from(argparse.Namespace(**{**vars(a), "n_train": max(a.sizes)}))
base_model, proc = load_model(a, ASRConfig(base_model=a.model))
os.makedirs(a.out, exist_ok=True); out = []
for strat in ["full", "lora", "adalora", "layer_lora"]:
    for n in a.sizes:
        cfg = ASRConfig(base_model=a.model, strategy=strat, epochs=a.epochs, lr=a.lr, adapt_layers=(7,) if not a.offline else (1,))
        m = A.apply_strategy(copy.deepcopy(base_model), cfg); A.train(m, proc, train_all[:n], cfg, log=lambda *_: None)
        h = A.transcribe(m, proc, [D.get_audio(r) for r in test_rows], use_generate=not a.offline)
        w = wer([r["text"] for r in test_rows], h); tr, _ = A.count_params(m)
        out.append(dict(strategy=strat, n_train=n, wer=round(w, 4), trainable_params=tr)); print(out[-1])
with open(f"{a.out}/datasize.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=out[0].keys()); wr.writeheader(); wr.writerows(out)
