"""Structured, secret-safe run tracing."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class RunTracer:
    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(f"paper_research_agent.{id(self)}")
        self.logger.setLevel(logging.INFO)
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        self.logger.addHandler(handler)

    def event(self, event: str, **fields: object) -> None:
        safe = {
            key: ("***" if any(secret in key.lower() for secret in ("key", "token", "secret")) else value)
            for key, value in fields.items()
        }
        self.logger.info(json.dumps({"event": event, **safe}, ensure_ascii=False, default=str))

    @contextmanager
    def timed(self, event: str, **fields: object) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.event(event, duration_ms=(time.perf_counter() - started) * 1000, **fields)

    def close(self) -> None:
        for handler in list(self.logger.handlers):
            handler.close()
            self.logger.removeHandler(handler)
