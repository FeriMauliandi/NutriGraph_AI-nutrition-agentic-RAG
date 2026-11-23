from src.agents.state import merge_tool_results


def _result(turn_id, call_id, item):
    return {"turn_id": turn_id, "call_id": call_id, "item": item}


def test_reducer_menggabungkan_hasil_paralel_turn_sama():
    left = [_result("t1", "t1-0", "nasi goreng")]
    right = [_result("t1", "t1-1", "tempe")]

    merged = merge_tool_results(left, right)

    assert [item["item"] for item in merged] == ["nasi goreng", "tempe"]


def test_reducer_membuang_turn_lama_dan_dedup_call_id():
    left = [_result("t1", "t1-0", "nasi goreng"), _result("t2", "t2-0", "tempe")]
    right = [_result("t2", "t2-0", "tempe")]

    merged = merge_tool_results(left, right)

    assert len(merged) == 1
    assert merged[0]["turn_id"] == "t2"


def test_reducer_tidak_mengubah_state_saat_write_kosong():
    left = [_result("t1", "t1-0", "nasi goreng")]
    assert merge_tool_results(left, []) == left
