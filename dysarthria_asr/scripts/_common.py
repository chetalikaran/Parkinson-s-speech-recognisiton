import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json, torch
from dsr import asr as A, data as D
from dsr.config import ASRConfig

def load_model(args, cfg):
    if args.offline: model, proc = A.tiny_offline_whisper(); cfg.lora_r = 8
    else: model, proc = A.load_whisper(cfg.base_model)
    return model, proc

def rows_from(args):
    if args.offline:
        return (D.make_synthetic_rows(args.n_train, "mild", 1), D.make_synthetic_rows(args.n_test, "mild", 2))
    return D.split_by_speaker_utterance(D.read_manifest(args.manifest))

def base_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", help="jsonl manifest (see dsr.data.build_torgo_manifest)")
    p.add_argument("--offline", action="store_true", help="tiny random Whisper + synthetic audio (no downloads)")
    p.add_argument("--model", default=ASRConfig.base_model)
    p.add_argument("--strategy", default="lora", choices=["full", "lora", "adalora", "layer_lora"])
    p.add_argument("--epochs", type=int, default=5); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--n_train", type=int, default=64); p.add_argument("--n_test", type=int, default=16)
    p.add_argument("--out", default="runs")
    return p
