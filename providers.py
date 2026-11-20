"""Answer-model providers with a shared streaming interface."""
from __future__ import annotations

import json
import threading
from typing import Iterator
from urllib.request import Request, urlopen

import config


class ModelProvider:
    """Provider contract used by the RAG answer generation path."""

    def stream(self, prompt: str) -> Iterator[str]:
        raise NotImplementedError


class LocalModelProvider(ModelProvider):
    def __init__(self) -> None:
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL)
            if self._tokenizer.pad_token_id is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            self._model = AutoModelForCausalLM.from_pretrained(
                config.LLM_MODEL,
                dtype=torch.float32,
                device_map="cpu",
            )
            self._model.eval()
        return self._tokenizer, self._model

    def stream(self, prompt: str) -> Iterator[str]:
        import threading
        from transformers import TextIteratorStreamer

        tokenizer, model = self._load()
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        def generate():
            import torch

            with torch.inference_mode():
                generation_kwargs = {
                    "input_ids": encoded["input_ids"],
                    "attention_mask": encoded.get("attention_mask"),
                    "max_new_tokens": config.MAX_NEW_TOKENS,
                    "do_sample": config.TEMPERATURE > 0,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
                    "streamer": streamer,
                }
                if config.TEMPERATURE > 0:
                    generation_kwargs["temperature"] = config.TEMPERATURE
                model.generate(**generation_kwargs)

        thread = threading.Thread(target=generate)
        thread.start()
        for piece in streamer:
            yield piece
        thread.join()


class OpenAICompatibleProvider(ModelProvider):
    """Minimal dependency-free client for OpenAI-compatible chat endpoints."""

    def stream(self, prompt: str) -> Iterator[str]:
        if not config.HOSTED_BASE_URL or not config.HOSTED_API_KEY or not config.HOSTED_MODEL:
            raise RuntimeError("Hosted provider requires HOSTED_BASE_URL, HOSTED_API_KEY, and HOSTED_MODEL")
        payload = json.dumps({
            "model": config.HOSTED_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": config.TEMPERATURE,
            "max_tokens": config.MAX_NEW_TOKENS,
            "stream": True,
        }).encode("utf-8")
        request = Request(
            config.HOSTED_BASE_URL.rstrip("/") + "/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {config.HOSTED_API_KEY}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=config.HOSTED_TIMEOUT_SECONDS) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    choice = json.loads(data).get("choices", [{}])[0]
                    piece = choice.get("delta", {}).get("content", "")
                except (ValueError, IndexError, TypeError):
                    piece = ""
                if piece:
                    yield piece


_provider = None
_provider_lock = threading.Lock()


def get_provider() -> ModelProvider:
    global _provider
    with _provider_lock:
        if _provider is None:
            if config.MODEL_PROVIDER == "hosted":
                _provider = OpenAICompatibleProvider()
            elif config.MODEL_PROVIDER == "local":
                _provider = LocalModelProvider()
            else:
                raise ValueError(f"Unsupported MODEL_PROVIDER: {config.MODEL_PROVIDER}")
        return _provider
