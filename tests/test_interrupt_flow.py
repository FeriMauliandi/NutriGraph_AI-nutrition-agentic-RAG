from typing import TypedDict

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

import src.agents.graph as graph_module
from src.agents.graph import build_graph
from src.agents.utils import RE_TIME


def test_native_interrupt_dan_resume():
    class State(TypedDict):
        answer: str

    def ask(state: State):
        value = interrupt({"question": "Lanjut?"})
        return {"answer": str(value)}

    workflow = StateGraph(State)
    workflow.add_node("ask", ask)
    workflow.set_entry_point("ask")
    workflow.add_edge("ask", END)
    graph = workflow.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "interrupt-basic"}}

    graph.invoke({"answer": ""}, config=config)
    snapshot = graph.get_state(config)
    assert snapshot.interrupts
    assert snapshot.interrupts[0].value["question"] == "Lanjut?"

    result = graph.invoke(Command(resume="ya"), config=config)
    assert result["answer"] == "ya"


def test_clarification_interrupt_lalu_resume(monkeypatch):
    """Workflow asli dengan node LLM/RAG diganti stub agar test offline."""

    def fake_intent(state):
        return {"intent": "track_diet"}

    def fake_extraction(state):
        time_match = RE_TIME.search(state.get("user_input", ""))
        return {
            "extracted_items": [
                {"asli": "nasi goreng", "english": "fried rice", "quantity": 1.0}
            ],
            "meal_time": time_match.group(0) if time_match else "",
        }

    def fake_api(state):
        return {
            "turn_id": "turn-1",
            "pending_tool_calls": [],
            "nutrition_data": {"summary": "stub"},
            "api_success": True,
            "failed_items": [],
        }

    def fake_aggregate(state):
        return {
            "nutrition_data": {"summary": "stub"},
            "nutrition_sources": [],
            "api_success": True,
            "failed_items": [],
        }

    def fake_rag(state):
        return {"literature_context": "stub literatur", "literature_sources": []}

    def fake_synth(state):
        return {
            "final_analysis": "analisis selesai",
            "analysis": {"summary": "ok"},
            "messages": [AIMessage(content="analisis selesai")],
        }

    monkeypatch.setattr(graph_module, "intent_node", fake_intent)
    monkeypatch.setattr(graph_module, "extraction_node", fake_extraction)
    monkeypatch.setattr(graph_module, "api_tool_node", fake_api)
    monkeypatch.setattr(graph_module, "aggregate_nutrition_node", fake_aggregate)
    monkeypatch.setattr(graph_module, "rag_node", fake_rag)
    monkeypatch.setattr(graph_module, "synthesizer_node", fake_synth)

    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": "clarification-flow"}}
    initial = {
        "messages": [],
        "tool_results": [],
        "user_input": "saya makan nasi goreng",
        "image_data": None,
        "intent": "",
        "extracted_items": [],
        "needs_clarification": False,
        "clarification_question": "",
        "clarification_type": "",
        "clarification_rounds": 0,
        "detected_from_image": False,
        "image_items_confirmed": False,
        "meal_time": "",
        "retry_count": 0,
        "retry_hint": "",
    }

    graph.invoke(initial, config=config)
    snapshot = graph.get_state(config)

    assert snapshot.interrupts
    question = snapshot.interrupts[0].value["question"]
    assert "porsi" in question.lower() or "waktu" in question.lower()
    assert snapshot.interrupts[0].value["clarification_type"] == "portion_time"

    result = graph.invoke(
        Command(resume="2 porsi nasi goreng jam 12 siang"), config=config
    )

    assert result["final_analysis"] == "analisis selesai"
    assert result["analysis"] == {"summary": "ok"}
    assert result["clarification_rounds"] == 1
    assert "2 porsi nasi goreng jam 12 siang" in [
        str(message.content) for message in result["messages"]
    ]
