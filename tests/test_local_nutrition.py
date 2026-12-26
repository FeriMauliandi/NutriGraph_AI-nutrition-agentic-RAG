import json
from unittest.mock import patch

import pytest

from src.core.config import settings
from src.tools.local_nutrition import find_local_food, is_plausible
from src.tools.nutrition_api import nutrition_lookup, nutrition_source_labels

USDA_HIT = {"found": True, "cal": 100, "pro": 1, "car": 2, "fat": 3, "source": "USDA"}


def _lookup(name, english="x", **kwargs):
    return json.loads(
        nutrition_lookup.invoke({"food_name": english, "indonesian_name": name, **kwargs})
    )


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Gado gado", "Gado-gado"),
        ("nasi putih", "Nasi"),
        ("telur", "Telur Ayam"),
        ("rendang", "Rendang sapi masakan"),
        ("randang sapi", "Rendang sapi masakan"),
    ],
)
def test_nama_cocok_ke_csv(name, expected):
    assert find_local_food(name)["description"] == expected


@pytest.mark.parametrize(
    "name",
    [
        "",
        "pizza",
        "ikan bakar",
        "teh",  # CSV: daun teh kering
        "mie goreng",  # CSV: nilai mi kering
        "bubur",  # CSV: lemak 60 g pada 60 kkal
        "nasi goreng",  # CSV: 276 kkal, makronya hanya ~162 kkal
    ],
)
def test_nama_ragu_atau_data_janggal_ditolak(name):
    assert find_local_food(name) is None


def test_is_plausible():
    assert is_plausible(180, 3, 0.3, 39.8)
    assert not is_plausible(60, 1, 60, 13)
    assert not is_plausible(359, 17.2, 68.2, 332)


@patch("src.tools.nutrition_api.get_usda_item")
def test_lokal_dipakai_tanpa_memanggil_usda(mock_usda):
    result = _lookup("rendang", "beef rendang", quantity=200, unit="gram")

    mock_usda.assert_not_called()
    assert result["source"] == "Database lokal"
    assert result["grams"] == 200.0
    assert result["cal"] == 386.0  # 193 kkal/100 g
    assert result["pro"] == 45.2


@patch("src.tools.nutrition_api.get_usda_item", return_value=USDA_HIT)
def test_fallback_usda_berlaku_per_item(mock_usda):
    results = [_lookup("rendang", "beef rendang"), _lookup("pizza", "pizza")]

    assert [r["source"] for r in results] == ["Database lokal", "USDA"]
    assert nutrition_source_labels(results) == [
        "Database makanan lokal (nutrition.csv)",
        "USDA FoodData Central API",
    ]


@patch("src.tools.nutrition_api.get_usda_item", return_value=USDA_HIT)
def test_csv_hilang_tetap_jatuh_ke_usda(mock_usda, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "NUTRITION_CSV_PATH", str(tmp_path / "tidak_ada.csv"))

    assert _lookup("rendang")["source"] == "USDA"
