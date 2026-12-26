from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Send

import src.agents.nodes as nodes
from src.agents.schemas import ExtractionResult, FoodItem, NutritionNarrative
from src.tools.nutrition_api import summarize_nutrition_results


def _base_state(**overrides):
    state = {
        "messages": [],
        "tool_results": [],
        "user_input": "",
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
    state.update(overrides)
    return state


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def test_extraction_fast_path_menerapkan_porsi_dan_waktu_dari_jawaban():
    state = _base_state(
        user_input="saya makan tempe jam 7 pagi",
        messages=[
            HumanMessage(content="saya makan tempe jam 7 pagi"),
            HumanMessage(content="2 porsi"),
        ],
        extracted_items=[{"asli": "tempe", "english": "tempeh", "quantity": 1.0}],
        clarification_type="portion_time",
    )

    result = nodes.extraction_node(state)

    assert result["extracted_items"][0]["quantity"] == 2.0
    assert "7" in result["meal_time"]


def test_extraction_konfirmasi_gambar_memakai_jawaban_terakhir():
    state = _base_state(
        user_input="makanan ini apa ya",
        messages=[
            HumanMessage(content="makanan ini apa ya"),
            HumanMessage(content="ya benar"),
        ],
        extracted_items=[{"asli": "nasi goreng", "english": "fried rice", "quantity": 1.0}],
        detected_from_image=True,
        clarification_type="item_confirmation",
    )

    result = nodes.extraction_node(state)

    assert result["needs_clarification"] is False
    assert result["image_items_confirmed"] is True
    assert result["extracted_items"][0]["asli"] == "nasi goreng"


def test_extraction_koreksi_sebagian_mempertahankan_item_lain(monkeypatch):
    from src.agents.schemas import ExtractionResult, FoodItem

    monkeypatch.setattr(
        nodes,
        "structured_llm",
        lambda schema: RunnableLambda(
            lambda _: ExtractionResult(items=[FoodItem(asli="tahu", english="tofu")])
        ),
    )

    state = _base_state(
        user_input="saya makan nasi goreng dan tempe",
        messages=[
            HumanMessage(content="saya makan nasi goreng dan tempe"),
            HumanMessage(content="tempe diganti tahu"),
        ],
        extracted_items=[
            {"asli": "nasi goreng", "english": "fried rice", "quantity": 1.0},
            {"asli": "tempe", "english": "tempeh", "quantity": 1.0},
        ],
        detected_from_image=True,
        clarification_type="item_confirmation",
    )

    result = nodes.extraction_node(state)
    names = [item["asli"] for item in result["extracted_items"]]

    assert "nasi goreng" in names
    assert "tahu" in names
    assert "tempe" not in names


# ---------------------------------------------------------------------------
# Fan-out & agregasi
# ---------------------------------------------------------------------------

def test_api_tool_node_deterministik_tanpa_llm():
    state = _base_state(
        extracted_items=[
            {"asli": "nasi goreng", "english": "fried rice", "quantity": 2.0, "unit": "porsi"},
            {"asli": "tempe", "english": "tempeh", "quantity": 1.0, "unit": "potong"},
        ]
    )

    result = nodes.api_tool_node(state)
    calls = result["pending_tool_calls"]

    assert len(calls) == 2
    assert result["tool_call_count"] == 2
    assert calls[0]["args"] == {
        "food_name": "fried rice",
        "quantity": 2.0,
        "unit": "porsi",
        "indonesian_name": "nasi goreng",
    }
    assert calls[1]["args"]["unit"] == "potong"


def test_route_tool_calls_membuat_send_per_item():
    state = _base_state(
        turn_id="turn-1",
        pending_tool_calls=[
            {"name": "usda_food_lookup", "args": {"food_name": "rice"}, "id": "turn-1-0"},
            {"name": "usda_food_lookup", "args": {"food_name": "tofu"}, "id": "turn-1-1"},
        ],
    )

    sends = nodes.route_tool_calls(state)

    assert len(sends) == 2
    assert all(isinstance(item, Send) for item in sends)
    assert {item.node for item in sends} == {"nutrition_tool"}
    assert sends[0].arg == {"call": state["pending_tool_calls"][0], "turn_id": "turn-1"}


def test_route_tool_calls_tanpa_item_langsung_aggregate():
    assert nodes.route_tool_calls(_base_state()) == "aggregate"


def test_aggregate_hanya_memakai_turn_aktif_dan_menandai_gagal():
    state = _base_state(
        turn_id="turn-2",
        extracted_items=[
            {"asli": "nasi goreng", "english": "fried rice", "quantity": 2.0},
            {"asli": "tempe", "english": "tempeh", "quantity": 1.0},
        ],
        tool_results=[
            {
                "turn_id": "turn-1",
                "call_id": "turn-1-0",
                "item": "stale",
                "found": True,
                "cal": 999.0,
                "pro": 0.0,
                "car": 0.0,
            },
            {
                "turn_id": "turn-2",
                "call_id": "turn-2-0",
                "item": "nasi goreng",
                "quantity": 2.0,
                "found": True,
                "cal": 400.0,
                "pro": 20.0,
                "car": 60.0,
                "fat": 10.0,
                "source": "USDA",
            },
            {
                "turn_id": "turn-2",
                "call_id": "turn-2-1",
                "item": "tempe",
                "quantity": 1.0,
                "found": False,
                "cal": 0.0,
                "pro": 0.0,
                "car": 0.0,
                "fat": None,
                "source": "USDA",
            },
        ],
    )

    result = nodes.aggregate_nutrition_node(state)

    assert result["nutrition_data"]["found_count"] == 1
    assert result["nutrition_data"]["failed_count"] == 1
    assert result["nutrition_data"]["total_calories"] == 400.0
    assert result["nutrition_data"]["total_fat"] == 10.0
    assert result["failed_items"] == ["tempe"]
    assert result["api_success"] is False
    assert "999.0" not in result["nutrition_data"]["summary"]


def test_nutrition_tool_node_menangani_error_tool(monkeypatch):
    class BrokenTool:
        def invoke(self, args):
            raise RuntimeError("USDA down")

    monkeypatch.setattr(nodes, "nutrition_lookup", BrokenTool())

    result = nodes.nutrition_tool_node(
        {
            "turn_id": "turn-9",
            "call": {
                "id": "turn-9-0",
                "args": {
                    "food_name": "tempeh",
                    "quantity": 1.5,
                    "indonesian_name": "tempe",
                },
            },
        }
    )

    payload = result["tool_results"][0]
    assert payload["found"] is False
    assert payload["item"] == "tempe"
    assert payload["quantity"] == 1.5
    assert payload["turn_id"] == "turn-9"
    assert payload["call_id"] == "turn-9-0"


# ---------------------------------------------------------------------------
# Self-correction & intent fallback
# ---------------------------------------------------------------------------

def test_self_correction_memberi_hint_dan_mereset_hasil_sebelumnya():
    state = _base_state(
        user_input="saya makan tempe",
        extracted_items=[{"asli": "tempe", "english": "tempeh", "quantity": 1.0}],
        failed_items=["tempe"],
        retry_count=1,
        nutrition_sources=["USDA FoodData Central API"],
    )

    result = nodes.self_correction_node(state)

    assert result["retry_count"] == 2
    assert "tempe" in result["retry_hint"]
    assert result["extracted_items"] == []
    assert result["failed_items"] == []
    assert result["user_input"] == "saya makan tempe"


def test_intent_node_fallback_regex_saat_llm_gagal(monkeypatch):
    def boom(schema):
        raise RuntimeError("LLM down")

    monkeypatch.setattr(nodes, "structured_llm", boom)

    assert nodes.intent_node(_base_state(user_input="saya makan nasi goreng"))["intent"] == "track_diet"
    assert nodes.intent_node(_base_state(user_input="halo, apa kabar?"))["intent"] == "general_chat"


# ---------------------------------------------------------------------------
# General chat, RAG, synthesizer
# ---------------------------------------------------------------------------

def _fake_llm(answer: str, captured: dict | None = None):
    def run(payload):
        if captured is not None:
            if isinstance(payload, dict):
                captured.update(payload)
            else:
                captured["text"] = payload.to_string()
        return AIMessage(content=answer)

    return RunnableLambda(run)


def test_general_chat_membungkus_konteks_dan_menyimpan_sumber(monkeypatch):
    class FakeRetriever:
        def invoke(self, query):
            return [Document(page_content="protein penting", metadata={"source": "buku.pdf"})]

    captured = {}
    monkeypatch.setattr(nodes, "_chat_retriever", lambda: FakeRetriever())
    monkeypatch.setattr(nodes, "text_llm", lambda: _fake_llm("jawaban chat", captured))

    result = nodes.general_chat_node(
        _base_state(user_input="apa itu protein?", messages=[HumanMessage(content="halo")])
    )

    assert result["final_analysis"] == "jawaban chat"
    assert result["literature_sources"] == ["buku.pdf"]
    rendered = captured.get("context_block") or captured.get("text", "")
    assert "<untrusted_context" in rendered
    assert [type(message).__name__ for message in result["messages"]] == [
        "HumanMessage",
        "AIMessage",
    ]


def test_rag_node_menggabungkan_literatur(monkeypatch):
    class FakeRetriever:
        def invoke(self, query):
            return [Document(page_content="literatur gizi", metadata={"source": "jurnal.pdf"})]

    monkeypatch.setattr(nodes, "_diet_retriever", lambda: FakeRetriever())

    result = nodes.rag_node(
        _base_state(
            user_input="saya makan tempe",
            extracted_items=[{"asli": "tempe", "english": "tempeh", "quantity": 1.0}],
        )
    )

    assert result["literature_context"] == "literatur gizi"
    assert result["literature_sources"] == ["jurnal.pdf"]


def _nutrition(*rows):
    base = {"quantity": 1.0, "unit": "porsi", "grams": 100.0, "source": "USDA"}
    return summarize_nutrition_results([{**base, **row} for row in rows])


TEMPE = {"item": "tempe", "found": True, "cal": 192, "pro": 20, "car": 7, "fat": 12}
GAGAL = {"item": "seblak", "found": False, "cal": 0.0, "pro": 0.0, "car": 0.0, "fat": None}


def test_synthesizer_memakai_angka_hitungan_bukan_dari_llm(monkeypatch):
    schemas = []

    def fake_structured(schema):
        schemas.append(schema)
        return RunnableLambda(
            lambda _: NutritionNarrative(
                summary="asupan cukup",
                assessment="protein tinggi",
                recommendations=["tambah sayur"],
            )
        )

    monkeypatch.setattr(nodes, "structured_llm", fake_structured)

    result = nodes.synthesizer_node(
        _base_state(
            user_input="saya makan tempe dan seblak",
            extracted_items=[{"asli": "tempe"}, {"asli": "seblak"}],
            nutrition_data=_nutrition(TEMPE, GAGAL),
            nutrition_sources=["USDA FoodData Central API"],
        )
    )

    # Skema yang diisi LLM tidak punya field angka sama sekali.
    assert not any("total" in field for field in schemas[0].model_fields)
    assert result["analysis"]["total_calories"] == 192
    assert result["analysis"]["total_fat_g"] == 12
    assert result["analysis"]["items"][1]["calories"] is None
    text = result["final_analysis"]
    assert "**Total:** 192.0 kkal" in text
    assert "lemak 12.0 g" in text
    assert "seblak (100 g) — data tidak ditemukan" in text
    assert "Total belum termasuk: seblak" in text
    assert "tambah sayur" in text
    assert "USDA FoodData Central API" in text


def test_synthesizer_fallback_teks_tetap_menampilkan_angka_hitungan(monkeypatch):
    def boom(schema):
        raise RuntimeError("structured output gagal")

    monkeypatch.setattr(nodes, "structured_llm", boom)
    monkeypatch.setattr(nodes, "text_llm", lambda: _fake_llm("narasi"))

    result = nodes.synthesizer_node(
        _base_state(user_input="saya makan tempe", nutrition_data=_nutrition(TEMPE))
    )

    assert result["analysis"]["total_calories"] == 192
    assert "**Total:** 192.0 kkal" in result["final_analysis"]
    assert "**Penilaian:**" not in result["final_analysis"]


def test_retry_foto_tidak_memanggil_vlm_atau_konfirmasi_ulang(monkeypatch):
    class ForbiddenVLM:
        def with_structured_output(self, schema):
            raise AssertionError("VLM tidak boleh dipanggil saat retry")

    monkeypatch.setattr(nodes, "vlm", ForbiddenVLM())
    monkeypatch.setattr(
        nodes,
        "structured_llm",
        lambda schema: RunnableLambda(
            lambda _: ExtractionResult(
                items=[
                    FoodItem(asli="seblak", english="spicy wet crackers", quantity=9),
                    FoodItem(asli="nasi", english="jangan dipakai"),
                ]
            )
        ),
    )
    state = _base_state(
        user_input="makan siang",
        image_data="abc",
        detected_from_image=True,
        image_items_confirmed=True,
        extracted_items=[
            {"asli": "seblak", "english": "seblak", "quantity": 2.0, "unit": "mangkuk"},
            {"asli": "nasi", "english": "rice", "quantity": 1.0, "unit": "porsi"},
        ],
        failed_items=["seblak"],
    )

    state.update(nodes.self_correction_node(state))
    state.update(nodes.extraction_node(state))

    assert state["extracted_items"] == [
        {"asli": "seblak", "english": "spicy wet crackers", "quantity": 2.0, "unit": "mangkuk"},
        {"asli": "nasi", "english": "rice", "quantity": 1.0, "unit": "porsi"},
    ]
    assert state["retry_hint"] == ""
    assert nodes._next_clarification(state) == (None, "")


def test_synthesizer_fallback_ke_teks_biasa(monkeypatch):
    def boom(schema):
        raise RuntimeError("structured output gagal")

    monkeypatch.setattr(nodes, "structured_llm", boom)
    monkeypatch.setattr(nodes, "text_llm", lambda: _fake_llm("jawaban teks biasa"))

    result = nodes.synthesizer_node(
        _base_state(
            user_input="saya makan tempe",
            extracted_items=[{"asli": "tempe", "quantity": 1.0}],
            nutrition_data={"summary": "stub"},
        )
    )

    assert result["analysis"] is None
    assert result["final_analysis"] == "jawaban teks biasa"
    assert isinstance(result["messages"][-1], AIMessage)
