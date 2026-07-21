"""LangChain-backed OpenAI-compatible LLM and BGE-M3 embedding providers."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import TypeVar

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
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
        model_options: dict[str, object] = {
            "model": model,
            "base_url": self.base_url,
            "api_key": api_key,
            "timeout": timeout,
        }
        if enable_thinking:
            # OpenAI-compatible vendors commonly expose thinking as an extra body field.
            model_options["extra_body"] = {"enable_thinking": True}
        self.chat_model = ChatOpenAI(**model_options)

    def generate(self, prompt: str, *, images: list[Path] | None = None) -> str:
        content: str | list[dict[str, object]] = prompt
        if images:
            if not self.supports_vision:
                raise ConfigurationError("Configured LLM does not support image input")
            blocks: list[dict[str, object]] = [{"type": "text", "text": prompt}]
            for image in images:
                encoded = base64.b64encode(image.read_bytes()).decode("ascii")
                media_type = mimetypes.guess_type(image.name)[0] or "image/png"
                blocks.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,{encoded}"},
                })
            content = blocks
        response = self.chat_model.invoke([HumanMessage(content=content)])
        return response.text

    def generate_structured(self, prompt: str, schema: type[T]) -> T:
        try:
            runnable = self.chat_model.with_structured_output(schema, method="function_calling")
            result = runnable.invoke(prompt)
            return result if isinstance(result, schema) else schema.model_validate(result)
        except Exception as exc:
            instruction = f"\nReturn only JSON matching this schema:\n{schema.model_json_schema()}"
            try:
                return schema.model_validate_json(self.generate(prompt + instruction))
            except Exception as fallback_exc:
                raise StructuredOutputError(
                    f"Invalid structured LLM output: {fallback_exc}"
                ) from exc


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
