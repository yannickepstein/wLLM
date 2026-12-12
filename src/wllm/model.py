import torch

from transformers import AutoModelForCausalLM
from transformers.cache_utils import Cache

class Model:
    def __init__(self, checkpoint: str = "distilgpt2"):
        self.device = torch.device("mps")
        self.network = AutoModelForCausalLM.from_pretrained(checkpoint).to(self.device)
        self.network.eval()

    @torch.inference_mode()
    def next_token(self, token_ids: list[int], cache: Cache | None = None) -> tuple[int, Cache]:
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        output = self.network(input_ids=input_ids, cache=cache, use_cache=True)
        token_id = output.logits[0, -1].argmax().item()
        return token_id, output.cache
