"""Provider factories kept outside business services."""

from paper_research_agent.config import Settings
from paper_research_agent.rag.reranking import LazyBgeReranker

from .fakes import FakeEmbedding, FakeLLM
from .providers import BgeM3Embedding, OpenAICompatibleLLM


def create_llm(settings: Settings, *, offline: bool = False):
    if offline:
        return FakeLLM()
    return OpenAICompatibleLLM(
        model=settings.llm.model,
        base_url=settings.llm.base_url,
        api_key=settings.llm.api_key,
        timeout=settings.agent.llm_timeout,
        supports_vision=settings.llm.supports_vision,
        enable_thinking=settings.llm.enable_thinking,
    )


def create_embedding(settings: Settings, *, offline: bool = False):
    if offline:
        return FakeEmbedding()
    return BgeM3Embedding(settings.embedding.model, settings.embedding.device)


def create_reranker(settings: Settings, *, offline: bool = False):
    if offline or not settings.retrieval.enable_reranker:
        return None
    return LazyBgeReranker(
        settings.reranker.model,
        device=settings.reranker.device,
        batch_size=settings.reranker.batch_size,
        max_length=settings.reranker.max_length,
    )
