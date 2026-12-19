"""Acoustic model stage: Whisper fine-tuning with full / LoRA / AdaLoRA / layer-selective LoRA."""
from __future__ import annotations
import random, copy
import numpy as np, torch
from torch.utils.data import DataLoader
from .config import ASRConfig, SAMPLE_RATE
from .data import get_audio, CharTokenizer
from .features import preprocess

def load_whisper(name: str, device=None):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    model = WhisperForConditionalGeneration.from_pretrained(name)
    proc = WhisperProcessor.from_pretrained(name)
    return model.to(device or ("cuda" if torch.cuda.is_available() else "cpu")), proc

def tiny_offline_whisper(seed=0):
    """Random-init mini Whisper + char tokenizer. For tests/demos without internet or GPU."""
    from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperFeatureExtractor
    torch.manual_seed(seed)
    tok = CharTokenizer()
    cfg = WhisperConfig(vocab_size=len(tok), d_model=96, encoder_layers=3, decoder_layers=2,
                        encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=192,
                        decoder_ffn_dim=192, num_mel_bins=80, max_source_positions=1500,
                        max_target_positions=64, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                        decoder_start_token_id=1, suppress_tokens=[], begin_suppress_tokens=[])
    class P:  # minimal processor
        feature_extractor = WhisperFeatureExtractor(feature_size=80)
        tokenizer = tok
    return WhisperForConditionalGeneration(cfg), P()

def count_params(model):
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tr, sum(p.numel() for p in model.parameters())

def apply_strategy(model, cfg: ASRConfig):
    """Returns the model prepared for the chosen personalisation strategy."""
    s = cfg.strategy
    if s == "full":
        for p in model.parameters(): p.requires_grad = True
        return model
    from peft import LoraConfig, AdaLoraConfig, get_peft_model
    if s == "layer_lora":   # adapt only chosen encoder layers (Muthu et al., 2026)
        tm = [f"model.encoder.layers.{i}.self_attn.{m}" for i in cfg.adapt_layers for m in cfg.target_modules]
        peft_cfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, target_modules=tm)
    elif s == "lora":
        peft_cfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                              target_modules=list(cfg.target_modules))
    elif s == "adalora":    # Wagner et al., 2025
        peft_cfg = AdaLoraConfig(init_r=cfg.lora_r, target_r=max(4, cfg.lora_r // 2), lora_alpha=cfg.lora_alpha,
                                 lora_dropout=cfg.lora_dropout, target_modules=list(cfg.target_modules),
                                 total_step=cfg.epochs * 1000, tinit=0, tfinal=0)
    else:
        raise ValueError(s)
    return get_peft_model(model, peft_cfg)

def _features(proc, audios):
    return proc.feature_extractor([preprocess(a) for a in audios], sampling_rate=SAMPLE_RATE,
                                  return_tensors="pt").input_features

def _labels(proc, texts):
    tok = proc.tokenizer
    if hasattr(tok, "set_prefix_tokens"): tok.set_prefix_tokens(language="english", task="transcribe")
    ids = [tok.encode(t) if isinstance(tok, CharTokenizer) else tok(t).input_ids for t in texts]
    L = max(map(len, ids))
    return torch.tensor([x + [-100] * (L - len(x)) for x in ids])

def make_collate(proc):
    def collate(rows):
        return _features(proc, [get_audio(r) for r in rows]), _labels(proc, [r["text"] for r in rows])
    return collate

def train(model, proc, rows, cfg: ASRConfig, epochs=None, lr=None, log=print, device=None):
    device = device or next(model.parameters()).device
    dl = DataLoader(rows, batch_size=cfg.batch_size, shuffle=True, collate_fn=make_collate(proc))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr or cfg.lr, weight_decay=0.01)
    model.train(); hist = []
    for ep in range(epochs or cfg.epochs):
        tot = 0
        for feats, labels in dl:
            feats, labels = feats.to(device), labels.to(device)
            dec_in = labels[:, :-1].clone(); dec_in[dec_in == -100] = 0   # teacher forcing
            logits = model(input_features=feats, decoder_input_ids=dec_in).logits
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                                     labels[:, 1:].reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            tot += loss.item()
        hist.append(tot / max(1, len(dl))); log(f"epoch {ep+1} loss {hist[-1]:.4f}")
    model.eval(); return hist

@torch.no_grad()
def transcribe(model, proc, audios, device=None, use_generate=True, max_len=48, return_conf=False, language="en"):
    """Batch transcription. Greedy loop fallback keeps it working with the offline tiny model."""
    device = device or next(model.parameters()).device
    model.eval(); feats = _features(proc, audios).to(device)
    if use_generate and not isinstance(proc.tokenizer, CharTokenizer):
        ids = model.generate(input_features=feats, language=language, task="transcribe", num_beams=4, max_new_tokens=max_len)
        return proc.tokenizer.batch_decode(ids, skip_special_tokens=True)
    dec = torch.full((feats.size(0), 1), 1, dtype=torch.long, device=device); confs = []
    for _ in range(max_len):
        lg = model(input_features=feats, decoder_input_ids=dec).logits[:, -1]
        p = lg.softmax(-1); nxt = p.argmax(-1, keepdim=True); confs.append(p.max(-1).values)
        dec = torch.cat([dec, nxt], 1)
        if (nxt == 2).all(): break
    texts = [proc.tokenizer.decode([i for i in row[1:].tolist() if i != 2][: (row[1:].tolist().index(2) if 2 in row[1:].tolist() else None)])
             for row in dec]
    return (texts, torch.stack(confs, 1).mean(1).tolist()) if return_conf else texts

def save_adapter(model, path):
    model.save_pretrained(path)
