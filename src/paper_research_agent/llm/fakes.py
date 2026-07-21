"""Deterministic providers for tests, demos, and credential-free development."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class FakeEmbedding:
    """Small feature-hashing embedding with deterministic semantic token overlap."""

    def __init__(self, dimension: int = 64) -> None:
        self.dimension = dimension

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in re.findall(r"[\w\u4e00-\u9fff]+", text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            vector[index] += 1.0 if digest[4] % 2 else -1.0
        norm = sum(value * value for value in vector) ** 0.5
        return [value / norm for value in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeLLM:
    supports_vision = False
    chat_model = None

    def __init__(self, response: str | None = None) -> None:
        self.response = response
        self.calls: list[str] = []

    def generate(self, prompt: str, *, images: list[Path] | None = None) -> str:
        self.calls.append(prompt)
        if self.response is not None:
            return self.response
        evidence = [line for line in prompt.splitlines() if line.startswith("[EVIDENCE")]
        if not evidence:
            return "证据不足，无法给出可靠结论。"
        return "基于检索证据：" + " ".join(evidence[:3])

    def generate_structured(self, prompt: str, schema: type[T]) -> T:
        self.calls.append(prompt)
        return schema.model_validate_json(self.generate(prompt))
