"""python scripts/prepare_data.py torgo --root /data/TORGO --out data/torgo.jsonl"""
from _common import *
ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="ds", required=True)
t = sub.add_parser("torgo"); t.add_argument("--root", required=True); t.add_argument("--out", required=True)
u = sub.add_parser("uaspeech"); u.add_argument("--root", required=True); u.add_argument("--word_map", required=True)
u.add_argument("--intelligibility", required=True); u.add_argument("--out", required=True)
a = ap.parse_args()
rows = D.build_torgo_manifest(a.root, a.out) if a.ds == "torgo" else \
       D.build_uaspeech_manifest(a.root, a.word_map, a.intelligibility, a.out)
print(f"wrote {len(rows)} utterances to {a.out}")
