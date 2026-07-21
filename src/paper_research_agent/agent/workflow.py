"""Recoverable bounded LangGraph workflows for RAG, ReAct, and plan-execute."""

from __future__ import annotations

import concurrent.futures
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from paper_research_agent.config import AgentConfig
from paper_research_agent.domain.models import (
    AgentState,
    Evidence,
    PlanStep,
    ResearchPlan,
    ToolCallRecord,
)
from paper_research_agent.errors import TransientToolError

from .routing import IntentRouter


class ToolAgentState(TypedDict):
    """Private message state for the bounded tool-calling subgraph."""

    messages: Annotated[list[BaseMessage], add_messages]


class ResearchWorkflow:
    def __init__(
        self,
        config: AgentConfig,
        retriever,
        answer_service,
        checkpointer_path: Path,
        *,
        tools=None,
        memory_service=None,
        context_compressor=None,
        repository=None,
        tracer=None,
    ) -> None:
        self.config = config
        self.retriever = retriever
        self.answer_service = answer_service
        self.router = IntentRouter()
        self.tools = tools
        self.memory_service = memory_service
        self.context_compressor = context_compressor
        self.repository = repository
        self.tracer = tracer
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="paper-agent-tool"
        )
        self._deadlines: dict[str, float] = {}
        checkpointer_path.parent.mkdir(parents=True, exist_ok=True)
        self._checkpoint_connection = sqlite3.connect(checkpointer_path, check_same_thread=False)
        self.checkpointer = SqliteSaver(self._checkpoint_connection)
        self.graph = self._build().compile(checkpointer=self.checkpointer)

    def _build(self):
        graph = StateGraph(AgentState)
        graph.add_node("route", self._route)
        graph.add_node("clarify", self._clarify)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("evaluate", self._evaluate)
        graph.add_node("plan", self._plan)
        graph.add_node("init_react", self._init_react)
        graph.add_node("tool_agent", self._tool_agent)
        graph.add_node("execute_step", self._execute_step)
        graph.add_node("replan", self._replan)
        graph.add_node("synthesize", self._synthesize)
        graph.add_node("verify", self._verify)
        graph.add_edge(START, "route")
        graph.add_conditional_edges("route", self._after_route, {
            "clarify": "clarify", "direct": "retrieve", "planned": "plan", "react": "init_react",
        })
        graph.add_edge("clarify", END)
        graph.add_edge("plan", "execute_step")
        graph.add_conditional_edges("init_react", self._after_init_react, {
            "tool_agent": "tool_agent", "execute_step": "execute_step",
        })
        graph.add_edge("tool_agent", "evaluate")
        graph.add_edge("replan", "execute_step")
        graph.add_edge("execute_step", "evaluate")
        graph.add_conditional_edges("retrieve", self._after_retrieve, {
            "evaluate": "evaluate", "partial": "synthesize",
        })
        graph.add_conditional_edges("evaluate", self._after_evaluate, {
            "retrieve": "retrieve", "execute": "execute_step", "replan": "replan",
            "synthesize": "synthesize",
        })
        graph.add_edge("synthesize", "verify")
        graph.add_edge("verify", END)
        return graph

    def _route(self, state: AgentState) -> dict:
        decision = self.router.route(state.user_query, len(state.target_document_ids))
        memories = (
            self.memory_service.retrieve(state.user_query, "default", "default")
            if self.memory_service else []
        )
        if self.tracer:
            self.tracer.event(
                "intent", run_id=state.run_id, thread_id=state.thread_id,
                intent=decision.intent, confidence=decision.confidence,
            )
        return {
            "intent": decision.intent, "intent_confidence": decision.confidence,
            "memory_context": memories,
            "agent_step_count": state.agent_step_count + 1,
        }

    @staticmethod
    def _after_route(state: AgentState) -> str:
        if state.intent in {"clarification", "library_management"}:
            return "clarify"
        if state.intent in {"multi_paper_comparison", "research_extension"}:
            return "planned"
        if state.intent == "single_paper_close_reading":
            return "react"
        return "direct"

    @staticmethod
    def _clarify(state: AgentState) -> dict:
        message = (
            "该请求属于论文库管理，请使用确定性的 ingest/list/delete 命令。"
            if state.intent == "library_management"
            else "需要先明确目标论文（document_id），再继续检索和回答。"
        )
        return {"draft_answer": message, "terminal_status": "needs_clarification"}

    def _retrieve(self, state: AgentState) -> dict:
        if self._expired(state):
            return {
                "terminal_status": "partial",
                "errors": [*state.errors, "Reached total_task_timeout"],
            }
        if state.agent_step_count >= self.config.max_agent_steps:
            return {
                "terminal_status": "partial",
                "errors": [*state.errors, "Reached max_agent_steps before sufficient evidence"],
            }
        query = state.sub_questions[state.current_step] if state.sub_questions else state.user_query
        try:
            rewritten = list(state.rewritten_queries)
            retrieval_config = getattr(self.retriever, "config", None)
            if (
                getattr(retrieval_config, "enable_query_rewrite", False)
                and not rewritten
                and self._is_complex(query)
            ):
                rewrite_prompt = (
                    "Rewrite this research question into at most 3 focused retrieval queries. "
                    "Return one query per line and do not answer it:\n" + query
                )
                rewritten = [
                    line.strip(" -0123456789.")
                    for line in self.answer_service.llm.generate(rewrite_prompt).splitlines()
                    if line.strip()
                ][:3]
            hyde_query = None
            if getattr(retrieval_config, "enable_hyde", False) and state.retry_count > 0:
                hyde_query = self.answer_service.llm.generate(
                    "Write a short hypothetical evidence passage for dense retrieval only. "
                    "Do not treat it as factual evidence:\n" + state.user_query
                )
            result = self._call_tool(
                self.retriever.retrieve,
                query,
                target_document_ids=state.target_document_ids,
                rewritten_queries=rewritten,
                hyde_query=hyde_query,
            )
            evidence = self.retriever.to_evidence(result)
            if self.tracer:
                self.tracer.event(
                    "retrieval", run_id=state.run_id, query=query,
                    candidates=result.candidate_document_ids,
                    dense_bm25_rrf=[hit.model_dump(mode="json") for hit in result.hits],
                )
            merged = {item.evidence_id: item for item in [*state.retrieved_evidence, *evidence]}
            return {
                "retrieved_evidence": list(merged.values()),
                "rewritten_queries": rewritten,
                "tool_history": [*state.tool_history, ToolCallRecord(
                    tool_name="retrieve_evidence",
                    arguments={"query": query, "document_ids": state.target_document_ids},
                    outcome=f"retrieved {len(evidence)} evidence items",
                )],
                "agent_step_count": state.agent_step_count + 1,
            }
        except Exception as exc:
            return {
                "retry_count": state.retry_count + 1,
                "agent_step_count": state.agent_step_count + 1,
                "errors": [*state.errors, f"retrieval: {type(exc).__name__}: {exc}"],
            }

    @staticmethod
    def _is_complex(query: str) -> bool:
        facets = ("以及", "并且", "同时", "优缺点", "比较", " and ", " versus ", ";")
        return len(query) > 120 or sum(item in query.lower() for item in facets) >= 2

    def _after_retrieve(self, state: AgentState) -> str:
        if state.terminal_status == "partial" or (
            state.retry_count > self.config.max_retrieval_retries
        ):
            return "partial"
        return "evaluate"

    def _evaluate(self, state: AgentState) -> dict:
        documents = {item.document_id for item in state.retrieved_evidence}
        required = set(state.target_document_ids)
        sufficient = bool(state.retrieved_evidence) and (not required or required <= documents)
        selected = sorted(state.retrieved_evidence, key=lambda item: (-item.score, item.chunk_id))[:12]
        update: dict = {
            "selected_evidence": selected,
            "evidence_sufficient": sufficient,
            "agent_step_count": state.agent_step_count + 1,
        }
        if not sufficient and state.retry_count >= self.config.max_retrieval_retries:
            update["terminal_status"] = "partial"
            update["errors"] = [*state.errors, "Evidence remains insufficient after retries"]
        elif not sufficient:
            update["retry_count"] = state.retry_count + 1
        return update

    def _after_evaluate(self, state: AgentState) -> str:
        if state.terminal_status in {"partial", "failed"}:
            return "synthesize"
        if state.intent in {"multi_paper_comparison", "research_extension", "single_paper_close_reading"}:
            if state.current_step < len(state.sub_questions) and state.agent_step_count < self.config.max_agent_steps:
                return "execute"
            if (
                state.intent in {"multi_paper_comparison", "research_extension"}
                and not state.evidence_sufficient
                and state.replan_count < self.config.max_replans
                and state.agent_step_count < self.config.max_agent_steps
            ):
                return "replan"
            return "synthesize"
        if not state.evidence_sufficient and state.terminal_status is None:
            return "retrieve"
        return "synthesize"

    def _plan(self, state: AgentState) -> dict:
        dimensions = (
            ["研究问题与核心假设", "方法架构与关键创新", "实验、优缺点与适用场景"]
            if state.intent == "multi_paper_comparison"
            else ["定位论文局限及原始证据", "提出方法修改与理论动机", "设计风险、数据、baseline、最小实验、消融与指标"]
        )
        steps = [
            PlanStep(
                step_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{state.run_id}:step:{index}")),
                description=dimension, target_document_ids=state.target_document_ids,
            )
            for index, dimension in enumerate(dimensions)
        ]
        return {
            "plan": ResearchPlan(
                objective=state.user_query, steps=steps,
                completion_criteria=["All target papers have evidence", "Every key claim is cited"],
            ),
            "sub_questions": [f"{state.user_query}\n重点检索：{item}" for item in dimensions],
            "current_step": 0,
            "agent_step_count": state.agent_step_count + 1,
        }

    def _init_react(self, state: AgentState) -> dict:
        questions = [
            f"{state.user_query}\n检索研究问题、核心结论和方法流程",
            f"{state.user_query}\n检索关键模块、公式、实验设置与结果",
            f"{state.user_query}\n检索优点、局限和可继续追问方向",
        ]
        return {
            "sub_questions": questions,
            "current_step": 0,
        }

    def _after_init_react(self, state: AgentState) -> str:
        llm = self.answer_service.llm
        if (
            self.config.enable_tool_calling
            and self.tools is not None
            and getattr(llm, "chat_model", None) is not None
        ):
            return "tool_agent"
        return "execute_step"

    def _tool_agent(self, state: AgentState) -> dict:
        """Run an LLM-selected, document-scoped tool loop with deterministic fallback."""

        if self._expired(state):
            return {
                "terminal_status": "partial",
                "errors": [*state.errors, "Reached total_task_timeout"],
            }
        if state.agent_step_count >= self.config.max_agent_steps:
            return {
                "terminal_status": "partial",
                "errors": [*state.errors, "Reached max_agent_steps before tool calling"],
            }
        history: list[ToolCallRecord] = []
        evidence: list[Evidence] = []
        errors = list(state.errors)
        started = time.monotonic()
        try:
            scoped_tools = self.tools.for_documents(
                state.target_document_ids, runner=self._call_tool
            )
            chat_model = self.answer_service.llm.chat_model
            model_with_tools = chat_model.bind_tools(scoped_tools)
            tool_node = ToolNode(scoped_tools, handle_tool_errors=True)

            def call_model(agent_state: ToolAgentState) -> dict:
                completed_rounds = sum(
                    isinstance(message, AIMessage) and bool(message.tool_calls)
                    for message in agent_state["messages"]
                )
                active_model = (
                    model_with_tools
                    if completed_rounds < self.config.max_tool_rounds
                    else chat_model
                )
                return {"messages": [active_model.invoke(agent_state["messages"])]}

            def after_model(agent_state: ToolAgentState) -> str:
                last_message = agent_state["messages"][-1]
                completed_rounds = sum(
                    isinstance(message, AIMessage) and bool(message.tool_calls)
                    for message in agent_state["messages"]
                )
                if (
                    isinstance(last_message, AIMessage)
                    and last_message.tool_calls
                    and completed_rounds <= self.config.max_tool_rounds
                ):
                    return "tools"
                return "end"

            builder = StateGraph(ToolAgentState)
            builder.add_node("agent", call_model)
            builder.add_node("tools", tool_node)
            builder.add_edge(START, "agent")
            builder.add_conditional_edges("agent", after_model, {"tools": "tools", "end": END})
            builder.add_edge("tools", "agent")
            tool_graph = builder.compile()

            system_prompt = (
                "You control evidence collection for an academic close-reading task. "
                "Use only the available tools and only the application-selected papers. "
                "You must call retrieve_evidence at least once. Use focused follow-up "
                "queries when the first result does not cover methods, experiments, and "
                "limitations. Use get_section only for a named section, inspect_media only "
                "for visual questions, and memory only as non-evidentiary context. Stop "
                "when citation-ready evidence is sufficient; do not write the final answer."
            )
            result = tool_graph.invoke(
                {
                    "messages": [
                        SystemMessage(content=system_prompt),
                        HumanMessage(
                            content=(
                                f"Question: {state.user_query}\n"
                                f"Selected document IDs: {state.target_document_ids}"
                            )
                        ),
                    ]
                },
                config={"recursion_limit": self.config.max_tool_rounds * 2 + 4},
            )
            call_metadata: dict[str, tuple[str, dict]] = {}
            for message in result["messages"]:
                if isinstance(message, AIMessage):
                    for call in message.tool_calls:
                        call_metadata[call["id"]] = (call["name"], call["args"])
                elif isinstance(message, ToolMessage):
                    name, arguments = call_metadata.get(
                        message.tool_call_id, (message.name or "unknown_tool", {})
                    )
                    history.append(ToolCallRecord(
                        tool_name=name,
                        arguments=arguments,
                        outcome=self._tool_message_summary(message),
                    ))
                    artifact = message.artifact
                    if isinstance(artifact, dict) and artifact.get("kind") == "evidence":
                        for item in artifact.get("items", []):
                            evidence.append(self._validate_evidence(item))
        except Exception as exc:
            errors.append(f"tool agent: {type(exc).__name__}: {exc}")

        # Tool choice remains advisory: a model that declines or fails to call retrieval
        # cannot bypass the graph's evidence requirement.
        if not evidence:
            try:
                result = self._call_tool(
                    self.retriever.retrieve,
                    state.user_query,
                    target_document_ids=state.target_document_ids,
                )
                evidence = self.retriever.to_evidence(result)
                history.append(ToolCallRecord(
                    tool_name="retrieve_evidence",
                    arguments={
                        "query": state.user_query,
                        "document_ids": state.target_document_ids,
                        "fallback": True,
                    },
                    outcome=f"retrieved {len(evidence)} evidence items",
                ))
            except Exception as exc:
                errors.append(f"tool fallback: {type(exc).__name__}: {exc}")

        elapsed_ms = (time.monotonic() - started) * 1000
        if history:
            history[-1].duration_ms = elapsed_ms
        merged = {
            item.evidence_id: item for item in [*state.retrieved_evidence, *evidence]
        }
        return {
            "retrieved_evidence": list(merged.values()),
            "current_step": len(state.sub_questions),
            "tool_history": [*state.tool_history, *history],
            "agent_step_count": state.agent_step_count + max(1, len(history)),
            "errors": errors,
        }

    @staticmethod
    def _validate_evidence(value) -> Evidence:
        return value if isinstance(value, Evidence) else Evidence.model_validate(value)

    @staticmethod
    def _tool_message_summary(message: ToolMessage) -> str:
        content = message.content
        if isinstance(content, str):
            return content[:240]
        return str(content)[:240]

    def _replan(self, state: AgentState) -> dict:
        covered = {item.document_id for item in state.retrieved_evidence}
        missing = [item for item in state.target_document_ids if item not in covered]
        description = f"补充缺失论文证据：{', '.join(missing) or '低覆盖维度'}"
        plan = state.plan.model_copy(deep=True) if state.plan else ResearchPlan(
            objective=state.user_query, steps=[]
        )
        plan.steps.append(PlanStep(
            step_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{state.run_id}:replan:{state.replan_count}")),
            description=description, target_document_ids=missing or state.target_document_ids,
        ))
        return {
            "plan": plan,
            "sub_questions": [*state.sub_questions, f"{state.user_query}\n{description}"],
            "replan_count": state.replan_count + 1,
            "tool_history": [*state.tool_history, ToolCallRecord(
                tool_name="replan", arguments={"missing_document_ids": missing},
                outcome=description,
            )],
        }

    def _execute_step(self, state: AgentState) -> dict:
        if self._expired(state):
            return {
                "terminal_status": "partial",
                "errors": [*state.errors, "Reached total_task_timeout"],
            }
        if state.agent_step_count >= self.config.max_agent_steps:
            return {
                "terminal_status": "partial",
                "errors": [*state.errors, "Reached max_agent_steps during plan execution"],
            }
        query = state.sub_questions[state.current_step]
        try:
            result = self._call_tool(
                self.retriever.retrieve,
                query,
                target_document_ids=state.target_document_ids,
            )
            evidence = self.retriever.to_evidence(result)
            merged = {item.evidence_id: item for item in [*state.retrieved_evidence, *evidence]}
            plan = state.plan.model_copy(deep=True) if state.plan else None
            if plan:
                plan.steps[state.current_step].status = "completed" if evidence else "failed"
                plan.steps[state.current_step].result = f"Retrieved {len(evidence)} evidence items"
            return {
                "retrieved_evidence": list(merged.values()), "plan": plan,
                "current_step": state.current_step + 1,
                "tool_history": [*state.tool_history, ToolCallRecord(
                    tool_name="retrieve_evidence",
                    arguments={"query": query, "document_ids": state.target_document_ids},
                    outcome=f"retrieved {len(evidence)} evidence items",
                )],
                "agent_step_count": state.agent_step_count + 1,
            }
        except Exception as exc:
            return {
                "retry_count": state.retry_count + 1,
                "errors": [*state.errors, f"step execution: {type(exc).__name__}: {exc}"],
                "current_step": state.current_step + 1,
                "agent_step_count": state.agent_step_count + 1,
            }

    def _synthesize(self, state: AgentState) -> dict:
        if self._expired(state):
            return {
                "draft_answer": state.draft_answer or "任务达到总超时限制，返回已有部分结果。",
                "terminal_status": "partial",
                "errors": [*state.errors, "Reached total_task_timeout"],
            }
        evidence = state.selected_evidence or state.retrieved_evidence
        if self.context_compressor:
            compressed = self.context_compressor.compress(
                user_query=state.user_query, messages=[], evidence=evidence,
                memories=state.memory_context, plan=state.plan,
                unresolved_questions=state.errors, important_decisions=[],
                tool_history=state.tool_history,
            )
            evidence = compressed.evidence
            if self.tracer:
                self.tracer.event(
                    "context_compression", run_id=state.run_id,
                    tokens_before=compressed.tokens_before, tokens_after=compressed.tokens_after,
                )
        visual_terms = ("figure", "table", "fig.", "图", "表", "图表")
        assets = (
            self.retriever.get_media_assets(state.user_query, state.target_document_ids)
            if any(term in state.user_query.lower() for term in visual_terms) else []
        )
        answer = self.answer_service.answer(
            state.user_query, evidence, run_id=state.run_id, intent=state.intent, assets=assets,
        )
        status = "partial" if state.terminal_status == "partial" else answer.terminal_status
        return {"draft_answer": answer.text, "terminal_status": status}

    def _verify(self, state: AgentState) -> dict:
        check = self.answer_service.verifier.verify(state.draft_answer, state.selected_evidence or state.retrieved_evidence)
        status = state.terminal_status
        if not check["valid"] and status == "completed":
            status = "partial"
        update = {"citation_check_result": check, "terminal_status": status or "partial"}
        final_state = state.model_copy(update=update)
        if self.repository:
            self.repository.save_run(final_state)
        if self.memory_service and state.draft_answer:
            self.memory_service.record_episode(
                user_id="default", project_id="default", question=state.user_query,
                task_type=state.intent, document_ids=state.target_document_ids,
                plan=state.plan.model_dump_json() if state.plan else "direct",
                conclusion=state.draft_answer, unresolved=state.errors,
                citation_ids=list(check["used"]),
            )
        if self.tracer:
            self.tracer.event(
                "terminal", run_id=state.run_id, status=update["terminal_status"],
                retries=state.retry_count, replans=state.replan_count,
                evidence_sufficient=state.evidence_sufficient,
            )
        return update

    def invoke(
        self,
        query: str,
        target_document_ids: list[str],
        *,
        thread_id: str | None = None,
        run_id: str | None = None,
    ) -> AgentState:
        thread_id = thread_id or str(uuid.uuid4())
        run_id = run_id or str(uuid.uuid4())
        initial = AgentState(
            user_query=query, target_document_ids=target_document_ids,
            thread_id=thread_id, run_id=run_id,
        )
        self._deadlines[run_id] = time.monotonic() + self.config.total_task_timeout
        try:
            result = self.graph.invoke(
                initial,
                config={
                    "configurable": {"thread_id": thread_id},
                    # Graph plumbing nodes do not count as Agent tool steps.
                    "recursion_limit": max(10, self.config.max_agent_steps * 4 + 4),
                },
            )
            return AgentState.model_validate(result)
        finally:
            self._deadlines.pop(run_id, None)

    def resume(self, thread_id: str) -> AgentState:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot.values:
            raise ValueError(f"No checkpoint exists for thread_id={thread_id}")
        if snapshot.next:
            result = self.graph.invoke(
                None,
                config={**config, "recursion_limit": max(10, self.config.max_agent_steps * 4 + 4)},
            )
            return AgentState.model_validate(result)
        return AgentState.model_validate(snapshot.values)

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._checkpoint_connection.close()

    def _expired(self, state: AgentState) -> bool:
        deadline = self._deadlines.get(state.run_id)
        return deadline is not None and time.monotonic() >= deadline

    def _call_tool(self, function, *args, **kwargs):
        future = self._executor.submit(function, *args, **kwargs)
        try:
            return future.result(timeout=self.config.tool_timeout)
        except TimeoutError as exc:
            if future.done():
                raise
            future.cancel()
            raise TransientToolError(
                f"Tool exceeded tool_timeout={self.config.tool_timeout}s"
            ) from exc
