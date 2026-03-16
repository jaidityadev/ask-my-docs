from __future__ import annotations

import logging
from typing import Protocol

from huggingface_hub import InferenceClient

logger = logging.getLogger(__name__)


class LLMClient(Protocol):
    """Protocol for LLM generation backends."""

    def generate(self, prompt: str, max_tokens: int = 512) -> str: ...


class HFInferenceClient:
    """Hugging Face Inference API client for open-source LLMs.

    Uses the free HF Inference API with models like Mistral-7B-Instruct.
    Swappable to local transformers pipeline via config.
    """

    def __init__(self, model: str, token: str | None = None):
        self.model = model
        self.client = InferenceClient(model=model, token=token)
        logger.info(f"Initialized HF Inference client: {model}")

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        """Generate text using HuggingFace Inference API."""
        response = self.client.text_generation(
            prompt,
            max_new_tokens=max_tokens,
            temperature=0.1,
            repetition_penalty=1.1,
            do_sample=True,
            return_full_text=False,
        )
        return response.strip()


class MockLLMClient:
    """Mock LLM for testing without API calls."""

    def __init__(self, response: str = "This is a mock response [Source 1]."):
        self._response = response

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        return self._response
