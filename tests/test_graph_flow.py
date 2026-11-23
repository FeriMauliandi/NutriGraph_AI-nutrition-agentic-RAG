from langgraph.checkpoint.memory import InMemorySaver

import src.agents.graph as graph_module
from src.agents.graph import app, build_graph, route_api_check, route_clarification, route_intent


def test_route_intent_general_chat():
    state = {"intent": "general_chat", "needs_clarification": False}
    assert route_intent(state) == "general_chat"


def test_route_intent_track_diet():
    state = {"intent": "track_diet", "needs_clarification": False}
    assert route_intent(state) == "extraction"


def test_route_clarification_resumes_extraction():
    state = {"needs_clarification": True}
    assert route_clarification(state) == "extraction"


def test_route_clarification_continues_to_tools():
    state = {"needs_clarification": False}
    assert route_clarification(state) == "api_tool"


def test_route_api_check_success():
    state = {"api_success": True, "retry_count": 0}
    assert route_api_check(state) == "rag"


def test_route_api_check_retry():
    state = {"api_success": False, "retry_count": 0}
    assert route_api_check(state) == "self_correction"


def test_route_api_check_max_retry():
    state = {"api_success": False, "retry_count": 2}
    assert route_api_check(state) == "rag"


def test_graph_compilation():
    assert app is not None
    assert build_graph(InMemorySaver()) is not None


def test_workflow_contains_expected_nodes():
    workflow = graph_module.build_workflow()
    nodes = set(workflow.nodes)
    assert {"intent_router", "extraction", "clarification", "nutrition_tool"} <= nodes
    assert {"aggregate", "self_correction", "rag", "synthesizer"} <= nodes
