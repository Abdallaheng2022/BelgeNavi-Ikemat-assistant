import os
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

LOCAL_COPY = Path(__file__).resolve().parent / "Qwen3-4B"
# Order: MODEL_NAME from .env, then models/Qwen3-4B if it was downloaded, then Hugging Face.
MODEL_NAME = os.getenv("MODEL_NAME") or (str(LOCAL_COPY) if LOCAL_COPY.exists() else "Qwen/Qwen3-4B")


class AIModel:
    def __init__(self, model_path: str = MODEL_NAME):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if torch.cuda.is_available():
            options = {
                "device_map": "auto",
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                ),
            }
        else:
            options = {"dtype": torch.bfloat16}  # works without a GPU, but slowly
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **options).eval()

    def get_model_output(self, messages, max_new_tokens: int = 1500) -> str:
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=False,  # the steps only fill JSON, and thinking made each one much slower
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        return self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


@lru_cache(maxsize=1)
def get_model() -> AIModel:
    """Load the model once. Before, it was loaded again for every question."""
    return AIModel()
