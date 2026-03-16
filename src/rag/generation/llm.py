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
        self.client = InferenceClient(token=token)
        logger.info(f"Initialized HF Inference client: {model}")

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        """Generate text using HuggingFace Inference API (chat completion)."""
        response = self.client.chat_completion(
            model=self.model,
            messages=[
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.1,
        )
        return response.choices[0].message.content.strip()


class MockLLMClient:
    """Mock LLM for testing without API calls."""

    def __init__(self, response: str = "This is a mock response [Source 1]."):
        self._response = response

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        return self._response
