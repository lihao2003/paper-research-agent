"""OpenAI-compatible LLM and BGE-M3 embedding providers."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import TypeVar

import httpx
from pydantic import BaseModel

from paper_research_agent.errors import ConfigurationError, StructuredOutputError

T = TypeVar("T", bound=BaseModel)


class OpenAICompatibleLLM:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        timeout: float = 60,
        supports_vision: bool = False,
        enable_thinking: bool = False,
    ) -> None:
        if not api_key:
            raise ConfigurationError("LLM_API_KEY is required for online LLM calls")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.supports_vision = supports_vision
        self.enable_thinking = enable_thinking

    def generate(self, prompt: str, *, images: list[Path] | None = None) -> str:
        content: str | list[dict[str, object]] = prompt
        if images:
            if not self.supports_vision:
                raise ConfigurationError("Configured LLM does not support image input")
            blocks: list[dict[str, object]] = [{"type": "text", "text": prompt}]
            for image in images:
                encoded = base64.b64encode(image.read_bytes()).decode("ascii")
                blocks.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                })
            content = blocks
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
        }
        if self.enable_thinking:
            # The OpenAI SDK's ``extra_body`` merges this vendor option into the
            # top-level JSON request.  This provider sends HTTP directly.
            payload["enable_thinking"] = True
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return str(response.json()["choices"][0]["message"]["content"])

    def generate_structured(self, prompt: str, schema: type[T]) -> T:
        instruction = (
            f"\nReturn only JSON matching this schema:\n{schema.model_json_schema()}"
        )
        try:
            return schema.model_validate_json(self.generate(prompt + instruction))
        except Exception as exc:
            raise StructuredOutputError(f"Invalid structured LLM output: {exc}") from exc


class BgeM3Embedding:
    """Dense BGE-M3 adapter. Sparse and multi-vector modes are reserved experiments."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device)
        self.dimension = int(self._model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._model.encode([text], normalize_embeddings=True)[0].tolist()
