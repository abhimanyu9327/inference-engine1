import math

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from infer.model import Transformer


def load_wikitext2_test() -> str:
    path = hf_hub_download(
        "Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset"
    )
    return "".join(pq.read_table(path).column("text").to_pylist())


@torch.inference_mode()
def perplexity(model: Transformer, token_ids: list[int], window: int) -> float:
    """exp(mean negative log-likelihood of each next token), over non-overlapping windows."""
    device = model.embed_tokens.weight.device
    total_loss, total_predicted = 0.0, 0
    for start in range(0, len(token_ids), window):
        ids = torch.tensor(token_ids[start : start + window], device=device)
        if len(ids) < 2:
            break
        logits = model(ids, torch.arange(len(ids), device=device))
        total_loss += F.cross_entropy(logits[:-1].float(), ids[1:], reduction="sum").item()
        total_predicted += len(ids) - 1
    return math.exp(total_loss / total_predicted)
