from __future__ import annotations

from pathlib import Path

from paper_research_agent.config import load_settings


def test_yaml_embedding_device_is_preserved_without_environment_override(
    tmp_path: Path, monkeypatch
) -> None:
    data = tmp_path / "data"
    config = tmp_path / "cuda.yaml"
    config.write_text(
        "\n".join([
            "paths:",
            f"  data_dir: '{data.as_posix()}'",
            f"  papers_dir: '{(data / 'papers').as_posix()}'",
            f"  assets_dir: '{(data / 'assets').as_posix()}'",
            f"  indexes_dir: '{(data / 'indexes').as_posix()}'",
            f"  chroma_dir: '{(data / 'chroma').as_posix()}'",
            f"  database_path: '{(data / 'database' / 'test.sqlite3').as_posix()}'",
            "embedding:",
            "  model: BAAI/bge-m3",
            "  device: cuda",
        ]),
        encoding="utf-8",
    )
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_DEVICE", raising=False)

    settings = load_settings(config)

    assert settings.embedding.model == "BAAI/bge-m3"
    assert settings.embedding.device == "cuda"
