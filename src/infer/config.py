import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    rope_theta: float
    rms_norm_eps: float
    tie_word_embeddings: bool
    eos_token_ids: tuple[int, ...]

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @classmethod
    def from_dir(cls, model_dir: Path) -> "ModelConfig":
        raw = json.loads((model_dir / "config.json").read_text())
        if raw["model_type"] != "qwen2":
            raise ValueError(f"expected a qwen2 checkpoint, got {raw['model_type']!r}")
        # The model only implements full attention with plain RoPE.
        if raw.get("use_sliding_window") or raw.get("rope_scaling"):
            raise ValueError("sliding-window attention and RoPE scaling are not supported")

        # config.json lists only <|im_end|>; generation_config.json adds <|endoftext|>.
        eos = raw["eos_token_id"]
        generation_config = model_dir / "generation_config.json"
        if generation_config.exists():
            eos = json.loads(generation_config.read_text()).get("eos_token_id", eos)
        eos_ids = tuple(eos) if isinstance(eos, list) else (eos,)

        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_layers=raw["num_hidden_layers"],
            num_heads=raw["num_attention_heads"],
            num_kv_heads=raw["num_key_value_heads"],
            rope_theta=raw["rope_theta"],
            rms_norm_eps=raw["rms_norm_eps"],
            tie_word_embeddings=raw["tie_word_embeddings"],
            eos_token_ids=eos_ids,
        )
