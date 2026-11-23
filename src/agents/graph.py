from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import RetryPolicy

from src.agents.nodes import (
    aggregate_nutrition_node,
    api_tool_node,
    clarification_node,
    extraction_node,
    general_chat_node,
    intent_node,
    nutrition_tool_node,
    rag_node,
    route_tool_calls,
    self_correction_node,
    synthesizer_node,
)
from src.agents.state import NutriGraphState
from src.core.config import settings

NODE_RETRY = RetryPolicy(max_attempts=settings.NODE_MAX_ATTEMPTS, initial_interval=0.5)


def route_intent(state: NutriGraphState) -> str:
    """Menentukan cabang utama setelah intent terdeteksi.

    Klarifikasi tidak lagi masuk lewat entry point: `interrupt()` membuat graph
    di-resume langsung di node clarification.
    """
    if state.get("intent") == "track_diet":
        return "extraction"
    return "general_chat"


def route_clarification(state: NutriGraphState) -> str:
    """Setelah user menjawab, olah jawaban di extraction atau lanjut ke API."""
    if state.get("needs_clarification"):
        return "extraction"
    return "api_tool"


def route_api_check(state: NutriGraphState) -> str:
    """Evaluasi apakah perlu self-correction atau lanjut ke RAG."""
    is_success = state.get("api_success", True)
    retry_count = int(state.get("retry_count", 0) or 0)
    if not is_success and retry_count < 2:
        return "self_correction"
    return "rag"


def build_workflow() -> StateGraph:
    workflow = StateGraph(NutriGraphState)

    # Nodes
    workflow.add_node("intent_router", intent_node, retry_policy=NODE_RETRY)
    workflow.add_node("general_chat", general_chat_node, retry_policy=NODE_RETRY)
    workflow.add_node("extraction", extraction_node, retry_policy=NODE_RETRY)
    workflow.add_node("clarification", clarification_node)
    workflow.add_node("api_tool", api_tool_node, retry_policy=NODE_RETRY)
    workflow.add_node("nutrition_tool", nutrition_tool_node, retry_policy=NODE_RETRY)
    workflow.add_node("aggregate", aggregate_nutrition_node, retry_policy=NODE_RETRY)
    workflow.add_node("self_correction", self_correction_node, retry_policy=NODE_RETRY)
    workflow.add_node("rag", rag_node, retry_policy=NODE_RETRY)
    workflow.add_node("synthesizer", synthesizer_node, retry_policy=NODE_RETRY)

    workflow.set_entry_point("intent_router")

    workflow.add_conditional_edges(
        "intent_router",
        route_intent,
        {
            "extraction": "extraction",
            "general_chat": "general_chat",
        },
    )

    # Percakapan umum selesai langsung.
    workflow.add_edge("general_chat", END)

    # Diet tracking: extraction <-> clarification (human-in-the-loop).
    workflow.add_edge("extraction", "clarification")
    workflow.add_conditional_edges(
        "clarification",
        route_clarification,
        {
            "extraction": "extraction",
            "api_tool": "api_tool",
        },
    )

    # Lookup deterministik -> fan-out paralel per item (Send) -> aggregate.
    workflow.add_conditional_edges(
        "api_tool",
        route_tool_calls,
        {
            "nutrition_tool": "nutrition_tool",
            "aggregate": "aggregate",
        },
    )
    workflow.add_edge("nutrition_tool", "aggregate")

    workflow.add_conditional_edges(
        "aggregate",
        route_api_check,
        {
            "self_correction": "self_correction",
            "rag": "rag",
        },
    )
    workflow.add_edge("self_correction", "extraction")
    workflow.add_edge("rag", "synthesizer")
    workflow.add_edge("synthesizer", END)

    return workflow


def build_graph(checkpointer=None):
    workflow = build_workflow()
    if checkpointer is None:
        return workflow.compile()
    return workflow.compile(checkpointer=checkpointer)


# Graph default untuk script/CLI. Backend memakai AsyncSqliteSaver sendiri.
app = build_graph(InMemorySaver())
