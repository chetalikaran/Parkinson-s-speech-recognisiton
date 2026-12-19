"""Central configuration. Edit here or override from the command line."""
from dataclasses import dataclass, field

SAMPLE_RATE = 16_000

@dataclass
class ASRConfig:
    base_model: str = "openai/whisper-small"   # whisper-tiny/base for CPU, medium if VRAM allows
    strategy: str = "lora"                     # full | lora | adalora | layer_lora
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple = ("q_proj", "v_proj")
    adapt_layers: tuple = (7,)                 # for layer_lora (Muthu et al., 2026)
    lr: float = 1e-4
    batch_size: int = 8
    epochs: int = 5
    language: str = "en"

@dataclass
class CorrectionConfig:
    base_model: str = "google/flan-t5-base"    # flan-t5-small for edge devices
    lora_r: int = 16
    lora_alpha: int = 32
    lr: float = 3e-4
    epochs: int = 5
    batch_size: int = 16
    max_len: int = 64

@dataclass
class FeedbackConfig:
    store_path: str = "data/corrections.jsonl"
    min_new_corrections: int = 50              # trigger re-adaptation
    replay_ratio: float = 0.5                  # old data mixed in to avoid forgetting
    drift_window: int = 30                     # utterances used to track rolling WER
    drift_threshold: float = 0.10              # relative WER rise that forces adaptation
    adapt_epochs: int = 2
