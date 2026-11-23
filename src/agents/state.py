from typing import Annotated, Any, Dict, List, NotRequired, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def merge_tool_results(
    left: Optional[List[Dict[str, Any]]], right: Optional[List[Dict[str, Any]]]
) -> List[Dict[str, Any]]:
    """Reducer hasil tool: gabungkan fan-out `Send` tanpa menyimpan turn lama.

    `Send` menulis hasil per item pada superstep yang sama, sehingga reducer harus
    bersifat akumulatif. Supaya checkpoint tidak membengkak, hasil dari `turn_id`
    sebelumnya dibuang saat turn baru mulai. Duplikat `call_id` (retry) ditimpa.
    """
    left = list(left or [])
    right = list(right or [])
    if not right:
        return left

    latest_turn = right[0].get("turn_id")
    if latest_turn:
        left = [item for item in left if item.get("turn_id") == latest_turn]

    merged: Dict[str, Dict[str, Any]] = {}
    for item in [*left, *right]:
        key = str(item.get("call_id") or item.get("item") or len(merged))
        merged[key] = item
    return list(merged.values())


class NutriGraphState(TypedDict):
    """State graph NutriGraph AI.

    `messages` memakai reducer `add_messages`; node sebaiknya hanya mengembalikan
    pesan baru, bukan seluruh riwayat. `tool_results` memakai reducer khusus
    agar hasil fan-out `Send` dari banyak item bisa digabung kembali.
    """

    messages: Annotated[List[AnyMessage], add_messages]
    tool_results: Annotated[List[Dict[str, Any]], merge_tool_results]

    user_input: str
    image_data: NotRequired[Optional[str]]
    intent: NotRequired[str]
    extracted_items: NotRequired[List[Dict[str, Any]]]
    needs_clarification: NotRequired[bool]
    clarification_question: NotRequired[str]
    clarification_type: NotRequired[str]
    clarification_rounds: NotRequired[int]
    detected_from_image: NotRequired[bool]
    image_items_confirmed: NotRequired[bool]
    meal_time: NotRequired[str]

    # Tool calling / fan-out
    turn_id: NotRequired[str]
    pending_tool_calls: NotRequired[List[Dict[str, Any]]]
    tool_call_count: NotRequired[int]
    nutrition_data: NotRequired[Dict[str, Any]]
    nutrition_sources: NotRequired[List[str]]
    api_success: NotRequired[bool]
    failed_items: NotRequired[List[str]]

    # Self-correction
    retry_count: NotRequired[int]
    retry_hint: NotRequired[str]

    # RAG & output
    literature_context: NotRequired[str]
    literature_sources: NotRequired[List[str]]
    analysis: NotRequired[Optional[Dict[str, Any]]]
    final_analysis: NotRequired[str]
    error_logs: NotRequired[List[str]]
