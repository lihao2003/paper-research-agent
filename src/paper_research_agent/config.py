"""Configuration loading with environment overrides and project-relative paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class PathsConfig(BaseModel):
    data_dir: Path = Path("data")
    papers_dir: Path = Path("data/papers")
    assets_dir: Path = Path("data/assets")
    indexes_dir: Path = Path("data/indexes")
    chroma_dir: Path = Path("data/chroma")
    database_path: Path = Path("data/database/paper_agent.sqlite3")


class ChunkingConfig(BaseModel):
    child_size: int = Field(700, ge=100)
    child_overlap: int = Field(100, ge=0)
    parent_max_length: int = Field(5000, ge=500)
    context_expansion: int = Field(1, ge=0)


class RetrievalConfig(BaseModel):
    paper_top_k: int = 10
    dense_top_k: int = 12
    bm25_top_k: int = 12
    final_top_k: int = 8
    reranker_candidate_top_k: int = Field(30, ge=1)
    rrf_k: int = 60
    enable_reranker: bool = False
    enable_query_rewrite: bool = False
    enable_hyde: bool = False
    enable_parent_expansion: bool = True
    per_document_quota: int = 4


class RerankerConfig(BaseModel):
    model: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cpu"
    batch_size: int = Field(4, ge=1)
    max_length: int = Field(512, ge=1)


class AgentConfig(BaseModel):
    max_agent_steps: int = Field(8, ge=1)
    max_tool_rounds: int = Field(4, ge=1)
    max_retrieval_retries: int = Field(2, ge=0)
    max_replans: int = Field(2, ge=0)
    tool_timeout: float = 30
    llm_timeout: float = 60
    total_task_timeout: float = 180
    enable_tool_calling: bool = True


class ContextConfig(BaseModel):
    max_context_tokens: int = 12000
    reserved_answer_tokens: int = 2500
    recent_message_count: int = 8
    evidence_token_budget: int = 6500
    memory_token_budget: int = 1200
    plan_token_budget: int = 1200


class VectorStoreConfig(BaseModel):
    backend: Literal["chroma", "milvus", "qdrant", "memory"] = "chroma"
    collection: str = "paper_chunks"


class LLMConfig(BaseModel):
    provider: str = "openai_compatible"
    model: str = "gpt-4.1-mini"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    supports_vision: bool = False
    enable_thinking: bool = False


class EmbeddingConfig(BaseModel):
    model: str = "BAAI/bge-m3"
    device: str = "cpu"


class Settings(BaseModel):
    project_root: Path
    paths: PathsConfig = PathsConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    reranker: RerankerConfig = RerankerConfig()
    agent: AgentConfig = AgentConfig()
    context: ContextConfig = ContextConfig()
    vector_store: VectorStoreConfig = VectorStoreConfig()
    llm: LLMConfig = LLMConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()

    def ensure_directories(self) -> None:
        for path in (
            self.paths.data_dir,
            self.paths.papers_dir,
            self.paths.assets_dir,
            self.paths.indexes_dir,
            self.paths.chroma_dir,
            self.paths.database_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


def load_settings(config_path: str | Path | None = None) -> Settings:
    root = Path(__file__).resolve().parents[2]
    selected = Path(config_path or os.getenv("PAPER_AGENT_CONFIG", root / "config/default.yaml"))
    if not selected.is_absolute(): # 如果不是绝对路径，就添加项目根目录
        selected = root / selected
    raw: dict[str, Any] = {}
    if selected.exists(): # 如果文件存在，就加载取配置
        raw = yaml.safe_load(selected.read_text(encoding="utf-8")) or {}
    
    raw["project_root"] = root
    llm = raw.setdefault("llm", {})
    llm["provider"] = os.getenv("LLM_PROVIDER", llm.get("provider", "openai_compatible"))
    llm["model"] = os.getenv("LLM_MODEL", llm.get("model", "gpt-4.1-mini"))
    llm["base_url"] = os.getenv("LLM_BASE_URL", llm.get("base_url", "https://api.openai.com/v1"))
    llm["api_key"] = os.getenv("LLM_API_KEY", "")
    embedding = raw.setdefault("embedding", {})
    embedding["model"] = os.getenv(
        "EMBEDDING_MODEL", embedding.get("model", "BAAI/bge-m3")
    )
    embedding["device"] = os.getenv(
        "EMBEDDING_DEVICE", embedding.get("device", "cpu")
    )
    reranker = raw.setdefault("reranker", {})
    reranker["model"] = os.getenv(
        "RERANKER_MODEL", reranker.get("model", "BAAI/bge-reranker-v2-m3")
    )
    reranker["device"] = os.getenv("RERANKER_DEVICE", reranker.get("device", "cpu"))
    for key, value in raw.get("paths", {}).items():
        value_path = Path(value)
        raw["paths"][key] = value_path if value_path.is_absolute() else root / value_path
    settings = Settings.model_validate(raw) # 验证配置
    settings.ensure_directories() # 确保目录存在
    return settings
