from langgraph.checkpoint.memory import InMemorySaver

import src.agents.graph as graph_module
from src.agents.graph import build_graph


def test_send_fanout_menggabungkan_hasil_paralel(monkeypatch):
    def fake_intent(state):
        return {"intent": "track_diet"}

    def fake_extraction(state):
        return {
            "extracted_items": [
                {"asli": "nasi goreng", "english": "fried rice", "quantity": 2.0},
                {"asli": "tempe", "english": "tempeh", "quantity": 1.0},
            ],
            "meal_time": "jam 12",
        }

    def fake_api(state):
        turn_id = "turn-send"
        return {
            "turn_id": turn_id,
            "pending_tool_calls": [
                {
                    "name": "usda_food_lookup",
                    "args": {
                        "food_name": "fried rice",
                        "quantity": 2.0,
                        "indonesian_name": "nasi goreng",
                    },
                    "id": f"{turn_id}-0",
                },
                {
                    "name": "usda_food_lookup",
                    "args": {
                        "food_name": "tempeh",
                        "quantity": 1.0,
                        "indonesian_name": "tempe",
                    },
                    "id": f"{turn_id}-1",
                },
            ],
            "api_success": True,
            "failed_items": [],
        }

    def fake_tool(payload):
        call = payload["call"]
        name = call["args"]["indonesian_name"]
        return {
            "tool_results": [
                {
                    "turn_id": payload["turn_id"],
                    "call_id": call["id"],
                    "item": name,
                    "quantity": call["args"]["quantity"],
                    "found": True,
                    "cal": 100.0,
                    "pro": 5.0,
                    "car": 10.0,
                    "source": "USDA",
                }
            ]
        }

    captured = {}

    def fake_aggregate(state):
        results = [
            result
            for result in state.get("tool_results", [])
            if result.get("turn_id") == "turn-send"
        ]
        captured["count"] = len(results)
        return {
            "nutrition_data": {"summary": f"{len(results)} hasil"},
            "nutrition_sources": ["USDA"],
            "api_success": True,
            "failed_items": [],
        }

    def fake_rag(state):
        return {"literature_context": "stub", "literature_sources": []}

    def fake_synth(state):
        return {
            "final_analysis": state["nutrition_data"]["summary"],
            "analysis": {"summary": "ok"},
            "messages": [],
        }

    monkeypatch.setattr(graph_module, "intent_node", fake_intent)
    monkeypatch.setattr(graph_module, "extraction_node", fake_extraction)
    monkeypatch.setattr(graph_module, "api_tool_node", fake_api)
    monkeypatch.setattr(graph_module, "nutrition_tool_node", fake_tool)
    monkeypatch.setattr(graph_module, "aggregate_nutrition_node", fake_aggregate)
    monkeypatch.setattr(graph_module, "rag_node", fake_rag)
    monkeypatch.setattr(graph_module, "synthesizer_node", fake_synth)

    graph = build_graph(InMemorySaver())
    result = graph.invoke(
        {
            "messages": [],
            "tool_results": [],
            "user_input": "2 porsi nasi goreng dan tempe jam 12 siang",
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
        },
        config={"configurable": {"thread_id": "send-fanout"}},
    )

    assert captured["count"] == 2
    assert result["final_analysis"] == "2 hasil"
