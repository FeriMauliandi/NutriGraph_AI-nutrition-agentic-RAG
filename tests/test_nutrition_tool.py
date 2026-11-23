import json
from unittest.mock import patch

from src.tools.nutrition_api import summarize_nutrition_results, usda_food_lookup


@patch("src.tools.nutrition_api.get_usda_item")
def test_usda_tool_mengalikan_quantity(mock_usda):
    mock_usda.return_value = {
        "found": True,
        "cal": 200,
        "pro": 10,
        "car": 30,
        "fat": 10,
        "source": "USDA",
        "description": "Fried rice",
        "basis": "per 100 g",
    }

    raw = usda_food_lookup.invoke(
        {
            "food_name": "fried rice",
            "quantity": 2,
            "unit": "porsi",
            "indonesian_name": "nasi goreng",
        }
    )
    result = json.loads(raw)

    # 2 porsi nasi = 300 g (asumsi 150 g/porsi), nilai per 100 g × 3.
    assert result["found"] is True
    assert result["grams"] == 300.0
    assert result["unit"] == "porsi"
    assert "150 g/porsi" in result["portion_note"]
    assert result["cal"] == 600.0
    assert result["pro"] == 30.0
    assert result["car"] == 90.0
    assert result["fat"] == 30.0
    assert result["item"] == "nasi goreng"


@patch("src.tools.nutrition_api.get_usda_item")
def test_usda_tool_fallback_ke_nama_indonesia(mock_usda):
    def fake_lookup(name):
        if name in {"tempe", "tempeh"}:
            return {"found": True, "cal": 50, "pro": 1, "car": 5, "fat": 2}
        return {"found": False}

    mock_usda.side_effect = fake_lookup

    result = json.loads(
        usda_food_lookup.invoke(
            {"food_name": "unknown english", "quantity": 1, "indonesian_name": "tempe"}
        )
    )

    assert result["found"] is True
    assert result["query"] in {"tempe", "tempeh"}
    assert mock_usda.call_count >= 2


@patch("src.tools.nutrition_api.get_usda_item")
def test_usda_tool_satuan_gram_dan_lembar(mock_usda):
    mock_usda.return_value = {
        "found": True,
        "cal": 250,
        "pro": 8,
        "car": 45,
        "fat": 4,
    }

    roti = json.loads(
        usda_food_lookup.invoke(
            {
                "food_name": "toast",
                "quantity": 2,
                "unit": "lembar",
                "indonesian_name": "roti bakar",
            }
        )
    )
    nasi = json.loads(
        usda_food_lookup.invoke(
            {
                "food_name": "rice",
                "quantity": 150,
                "unit": "gram",
                "indonesian_name": "nasi",
            }
        )
    )

    assert roti["grams"] == 60.0
    assert roti["cal"] == 150.0
    assert "30 g/lembar" in roti["portion_note"]

    assert nasi["grams"] == 150.0
    assert nasi["cal"] == 375.0
    assert "150 gram" in nasi["portion_note"]


def test_summary_menghitung_total_dan_item_gagal():
    results = [
        {"item": "nasi goreng", "quantity": 2, "found": True, "cal": 400, "pro": 20, "car": 60, "fat": 12, "source": "USDA"},
        {"item": "makanan ajaib", "quantity": 1, "found": False, "cal": 0, "pro": 0, "car": 0, "fat": None, "source": "USDA"},
    ]

    summary = summarize_nutrition_results(results, item_count=2)

    assert "400.0 Kalori" in summary["summary"]
    assert "12.0g Lemak" in summary["summary"]
    assert "Tidak ditemukan" in summary["summary"]
    assert summary["found_count"] == 1
    assert summary["failed_count"] == 1
    assert summary["failed_items"] == ["makanan ajaib"]
    assert summary["total_fat"] == 12.0


def test_summary_menandai_lemak_tidak_tersedia():
    results = [
        {"item": "roti", "quantity": 1, "found": True, "cal": 100, "pro": 3, "car": 20, "fat": None, "source": "USDA"},
    ]

    summary = summarize_nutrition_results(results, item_count=1)

    assert summary["total_fat"] is None
    assert summary["fat_missing_items"] == ["roti"]
    assert "Lemak tidak tersedia" in summary["summary"]
