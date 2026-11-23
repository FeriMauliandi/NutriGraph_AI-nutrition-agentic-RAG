import pytest
from fastapi.testclient import TestClient

from backend.main import app
from src.core.config import settings


@pytest.fixture(autouse=True)
def _isolated_storage(tmp_path, monkeypatch):
    """Jangan sentuh checkpoint/cache asli saat menjalankan test API."""
    monkeypatch.setattr(
        settings, "CHECKPOINT_DB_PATH", str(tmp_path / "checkpoints.sqlite")
    )
    monkeypatch.setattr(settings, "CACHE_DIR", str(tmp_path / "cache"))


class FakeSnapshot:
    def __init__(self, values):
        self.values = values
        self.interrupts = ()
        self.tasks = ()


class FakeGraph:
    """Graph stub agar test API tidak memanggil LLM, ChromaDB, atau jaringan."""

    def __init__(self):
        self.invocations = []

    async def aget_state(self, config):
        return FakeSnapshot(
            {
                "extracted_items": [{"asli": "nasi goreng", "quantity": 2}],
                "final_analysis": "analisis stub",
                "needs_clarification": False,
                "clarification_question": "",
                "analysis": {"summary": "analisis stub"},
            }
        )

    async def ainvoke(self, payload, config):
        self.invocations.append(payload)
        return {}


def test_read_root():
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "berjalan dengan lancar" in response.json()["message"]


def test_analyze_diet_endpoint_structure():
    with TestClient(app) as client:
        fake_graph = FakeGraph()
        app.state.graph = fake_graph

        response = client.post(
            "/api/v1/analyze",
            json={
                "user_input": "Saya makan 2 porsi nasi goreng",
                "session_id": "test_session_123",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["extracted_items"] == ["2x nasi goreng"]
        assert data["final_analysis"] == "analisis stub"
        assert data["needs_clarification"] is False
        assert data["analysis"] == {"summary": "analisis stub"}
        assert len(fake_graph.invocations) == 1


def test_analyze_rejects_empty_input():
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/analyze",
            json={"user_input": "", "session_id": "test_session_123"},
        )
        assert response.status_code == 422
