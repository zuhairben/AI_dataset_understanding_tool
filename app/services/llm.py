from __future__ import annotations

import asyncio
from functools import lru_cache

from app.core.config import Settings


@lru_cache(maxsize=2)
def _load_local_pipeline(model_name: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device,
        torch_dtype="auto",
        trust_remote_code=True,
    )
    return pipeline("text-generation", model=model, tokenizer=tokenizer)


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def generate(self, prompt: str) -> str | None:
        if self.settings.llm_provider.lower() != "local":
            return None

        try:
            return await asyncio.to_thread(self._generate_local, prompt)
        except (ImportError, OSError, RuntimeError):
            return None

    def _generate_local(self, prompt: str) -> str:
        generator = _load_local_pipeline(self.settings.llm_model, self.settings.llm_device)
        messages = [
            {"role": "system", "content": "Use only the provided dataset context. Be concise and cite evidence."},
            {"role": "user", "content": prompt},
        ]

        tokenizer = generator.tokenizer
        if hasattr(tokenizer, "apply_chat_template"):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = f"System: {messages[0]['content']}\nUser: {messages[1]['content']}\nAssistant:"

        outputs = generator(
            text,
            max_new_tokens=self.settings.llm_max_new_tokens,
            do_sample=False,
            return_full_text=False,
        )
        return outputs[0]["generated_text"].strip()
