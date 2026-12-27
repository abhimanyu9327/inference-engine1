from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from infer.config import ModelConfig
from infer.model import Transformer


def resolve_model_dir(name_or_path: str) -> Path:
    path = Path(name_or_path).expanduser()
    if path.is_dir():
        return path
    return Path(snapshot_download(name_or_path, allow_patterns=["*.json", "*.safetensors"]))


def load_state_dict(model_dir: Path, dtype: torch.dtype, device: str) -> dict[str, torch.Tensor]:
    state = {}
    for file in sorted(model_dir.glob("*.safetensors")):
        with safe_open(file, framework="pt") as f:
            for name in f.keys():  # noqa: SIM118
                # Convert one tensor at a time so peak memory stays near one copy of the model.
                tensor = f.get_tensor(name).to(device=device, dtype=dtype)
                state[name.removeprefix("model.")] = tensor
    return state


def load_model(
    model_dir: Path, dtype: torch.dtype = torch.float32, device: str = "cpu"
) -> Transformer:
    config = ModelConfig.from_dir(model_dir)
    # Build on the meta device (shapes only, no memory), then attach the loaded tensors directly.
    with torch.device("meta"):
        model = Transformer(config)
    model.load_state_dict(load_state_dict(model_dir, dtype, device), strict=True, assign=True)
    return model.eval()


def load_tokenizer(model_dir: Path) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_dir)
