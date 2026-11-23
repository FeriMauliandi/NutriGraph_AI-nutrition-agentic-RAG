from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import src.agents.graph as graph_module
from backend.main import app
from src.core.config import settings
from src.agents.utils import RE_TIME


def _fake_nodes(monkeypatch):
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
            "turn_id": "turn-api-1",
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
        return {"literature_context": "stub", "literature_sources": []}

    def fake_synth(state):
        return {
            "final_analysis": "analisis selesai",
            "analysis": {"summary": "analisis selesai"},
            "messages": [AIMessage(content="analisis selesai")],
        }

    monkeypatch.setattr(graph_module, "intent_node", fake_intent)
    monkeypatch.setattr(graph_module, "extraction_node", fake_extraction)
    monkeypatch.setattr(graph_module, "api_tool_node", fake_api)
    monkeypatch.setattr(graph_module, "aggregate_nutrition_node", fake_aggregate)
    monkeypatch.setattr(graph_module, "rag_node", fake_rag)
    monkeypatch.setattr(graph_module, "synthesizer_node", fake_synth)


def test_backend_interrupt_dan_resume(tmp_path, monkeypatch):
    _fake_nodes(monkeypatch)
    monkeypatch.setattr(settings, "CHECKPOINT_DB_PATH", str(tmp_path / "checkpoints.sqlite"))
    monkeypatch.setattr(settings, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(settings, "CHECKPOINT_KEEP_THREADS", 50)

    with TestClient(app) as client:
        first = client.post(
            "/api/v1/analyze",
            json={
                "user_input": "saya makan nasi goreng",
                "session_id": "api-flow-interrupt",
            },
        )
        assert first.status_code == 200
        first_data = first.json()
        assert first_data["needs_clarification"] is True
        assert "porsi" in first_data["clarification_question"].lower() or "waktu" in first_data[
            "clarification_question"
        ].lower()

        second = client.post(
            "/api/v1/analyze",
            json={
                "user_input": "2 porsi nasi goreng jam 12 siang",
                "session_id": "api-flow-interrupt",
            },
        )
        assert second.status_code == 200
        second_data = second.json()
        assert second_data["needs_clarification"] is False
        assert second_data["final_analysis"] == "analisis selesai"
        assert second_data["analysis"] == {"summary": "analisis selesai"}
