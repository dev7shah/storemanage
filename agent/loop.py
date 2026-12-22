from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.structured_output import ToolStrategy
from langchain_core.exceptions import LangChainException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from openai import OpenAIError
from pydantic import BaseModel, Field

from agent.client import StoreClientError
from agent.evidence import ground_report
from agent.policy import ActionProposal
from agent.tools import InvestigationReport, StoreToolbox, materialize_action_proposals
from agent.trace import RunTrace, TraceCallbackHandler, build_iterations_from_messages

SYSTEM_PROMPT = """You are a Store Operations AI Agent helping a store manager investigate e-commerce performance and propose safe corrective actions.

Follow these strict rules:
1. Investigate dynamically using your typed read tools and deterministic analysis tools. Never guess metrics or perform arithmetic over raw rows yourself.
2. Before submitting the report you MUST run all three tools with default arguments: `analyze_store_performance`, `analyze_change_impacts`, and `analyze_inventory_risks` so every figure comes from deterministic Python calculations.
3. Distinguish confirmed observations (directly measured metrics and recorded change events) from inferred causes. Never claim guaranteed future revenue recovery.
4. Separate current revenue-loss contributors from urgent forward-looking inventory risks. Rank findings by revenue impact and operational urgency.
5. Use exact product IDs. Explain inferred causes qualitatively. Python will supply measured evidence and names. Include severe declines, total stoppages and all non-healthy inventory risks.
6. Only propose restock orders when inventory coverage is urgent AND existing open restock orders are insufficient. Use the documented replenishment target from `analyze_inventory_risks` rather than arbitrary quantities.
7. Respect store safety policies in your proposals (prices must stay at or above unit cost, price changes cannot exceed 30% in one step, never discount out-of-stock products, restock quantities must be positive integers within supplier maximums).
8. You do NOT have write execution tools. When your investigation is complete, call the `InvestigationReport` tool with your findings and typed action proposals."""


class InvestigationResult(BaseModel):
    """Output of the bounded LangChain investigation."""

    report: InvestigationReport | None = None
    proposals: list[ActionProposal] = Field(default_factory=list)
    status: str
    error: str | None = None


def create_chat_model(
    api_key: str,
    model: str = "gpt-4o-mini",
    timeout: float = 60.0,
) -> ChatOpenAI:
    """Create the configured single-provider LangChain chat model."""
    return ChatOpenAI(
        model=model,
        api_key=api_key,  # type: ignore[arg-type]
        temperature=0.0,
        timeout=timeout,
        max_retries=6,
    )


def get_model_name(model: BaseChatModel) -> str:
    """Return a clean model identifier from a LangChain BaseChatModel."""
    return str(
        getattr(model, "model_name", None) or getattr(model, "model", None) or model._llm_type
    )


def run_investigation(
    user_request: str,
    model: BaseChatModel,
    toolbox: StoreToolbox,
    trace: RunTrace,
    max_iterations: int = 10,
) -> InvestigationResult:
    """Run LangChain's bounded create_agent loop without exposing direct write tools."""
    callback = TraceCallbackHandler()
    agent = create_agent(
        model=model,
        tools=toolbox.tools(),
        system_prompt=SYSTEM_PROMPT,
        middleware=[ModelCallLimitMiddleware(run_limit=max_iterations, exit_behavior="error")],
        response_format=ToolStrategy(InvestigationReport, handle_errors=True),
    )

    result = {}
    try:
        for state in agent.stream(
            stream_mode="values",
            input={"messages": [{"role": "user", "content": user_request}]},
            config={
                "callbacks": [callback],
                "recursion_limit": max_iterations * 2 + 6,
            },
        ):
            result = state
    except (ModelCallLimitExceededError, GraphRecursionError):
        err = f"Reached maximum model call limit ({max_iterations}) without completing report."
        trace.error = err
        trace.status = "failed"
        return InvestigationResult(status="max_iterations_reached", error=err)
    except (OpenAIError, LangChainException, StoreClientError, ValueError) as exc:
        trace.error = str(exc)
        trace.status = "failed"
        return InvestigationResult(status="provider_error", error=str(exc))
    finally:
        trace.iterations = build_iterations_from_messages(result.get("messages", []), callback)
        trace.deterministic_analysis = toolbox.analysis_results

    report = result.get("structured_response")
    if not isinstance(report, InvestigationReport):
        err = "Agent finished without returning a structured InvestigationReport."
        trace.error = err
        trace.status = "failed"
        return InvestigationResult(status="missing_structured_output", error=err)

    try:
        ground_report(report, toolbox.analysis_results)
        proposals = materialize_action_proposals(report, toolbox)
    except ValueError as exc:
        trace.error = str(exc)
        trace.status = "failed"
        return InvestigationResult(status="insufficient_evidence", error=trace.error)
    except StoreClientError as exc:
        err = f"Failed to resolve proposed product state: {exc}"
        trace.error = err
        trace.status = "failed"
        return InvestigationResult(status="invalid_proposal_product", error=err)

    trace.diagnosis = report.model_dump(exclude={"proposed_actions"})
    return InvestigationResult(
        report=report,
        proposals=proposals,
        status="investigation_completed",
    )
