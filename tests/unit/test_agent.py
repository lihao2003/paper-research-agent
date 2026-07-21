from __future__ import annotations

import time
from pathlib import Path

from paper_research_agent.agent.workflow import ResearchWorkflow
from paper_research_agent.config import AgentConfig
from paper_research_agent.llm.fakes import FakeLLM
from paper_research_agent.rag.answering import AnswerService


class FailingRetriever:
    def retrieve(self, *args, **kwargs):
        raise TimeoutError("temporary tool timeout")

    def to_evidence(self, result):
        return []


class SlowRetriever:
    def retrieve(self, *args, **kwargs):
        time.sleep(0.1)
        return None

    def to_evidence(self, result):
        return []


def test_agent_stops_at_max_steps(tmp_path: Path) -> None:
    workflow = ResearchWorkflow(
        AgentConfig(max_agent_steps=1, max_retrieval_retries=0),
        FailingRetriever(), AnswerService(FakeLLM()), tmp_path / "limit.sqlite3",
    )
    try:
        state = workflow.invoke("What is the method?", ["doc"])
        assert state.terminal_status == "partial"
        assert state.agent_step_count <= 2
    finally:
        workflow.close()


def test_tool_exception_retries_then_returns_partial(tmp_path: Path) -> None:
    workflow = ResearchWorkflow(
        AgentConfig(max_agent_steps=6, max_retrieval_retries=1),
        FailingRetriever(), AnswerService(FakeLLM()), tmp_path / "retry.sqlite3",
    )
    try:
        state = workflow.invoke("What is the method?", ["doc"])
        assert state.terminal_status == "partial"
        assert state.retry_count >= 1
        assert any("TimeoutError" in error for error in state.errors)
    finally:
        workflow.close()


def test_tool_timeout_is_enforced(tmp_path: Path) -> None:
    workflow = ResearchWorkflow(
        AgentConfig(max_agent_steps=4, max_retrieval_retries=0, tool_timeout=0.01),
        SlowRetriever(), AnswerService(FakeLLM()), tmp_path / "timeout.sqlite3",
    )
    try:
        state = workflow.invoke("What is the method?", ["doc"])
        assert state.terminal_status == "partial"
        assert any("TransientToolError" in error for error in state.errors)
    finally:
        workflow.close()
