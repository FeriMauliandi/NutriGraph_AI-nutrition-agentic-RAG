from unittest.mock import patch

from src.tools.nutrition_api import _score_candidate, get_usda_item


def test_kandidat_egg_white_ditolak_untuk_query_egg():
    whole = _score_candidate("egg", "Eggs, Grade A, Large, egg whole", "Foundation")
    white = _score_candidate("egg", "Eggs, Grade A, Large, egg white", "Foundation")
    dried = _score_candidate("egg", "Egg, whole, dried", "SR Legacy")

    assert whole is not None
    assert white is None
    assert dried is None


def test_kandidat_roti_bukan_melba_atau_zwieback():
    bread = _score_candidate(
        "toast", "Bread, white, commercially prepared, toasted", "Survey (FNDDS)"
    )
    melba = _score_candidate("toast", "Melba toast", "Survey (FNDDS)")
    zwieback = _score_candidate("toast", "Zwieback toast", "Survey (FNDDS)")

    assert bread is not None
    assert melba is None
    assert zwieback is None


def test_kandidat_prepared_ditolak_untuk_query_generik():
    rejected = [
        ("tofu", "Tofu yogurt"),
        ("apple", "Apple, candied"),
        ("potato", "Bread, potato"),
        ("potato", "Potato patty"),
        ("fish", "Fish broth"),
        ("fish", "Fish, fish sticks, frozen, prepared"),
        ("chicken", "Chicken, chicken roll, roasted"),
        ("banana", "Banana, baked"),
        ("cooking oil", "Asparagus, canned, cooked with oil"),
    ]

    for query, description in rejected:
        assert _score_candidate(query, description, "SR Legacy") is None, description


def test_vegetable_oil_diterima_untuk_query_cooking_oil():
    assert _score_candidate("cooking oil", "VEGETABLE OIL", "Branded") is not None


def test_query_rice_tidak_memilih_tepung():
    assert _score_candidate("rice", "Rice flour", "SR Legacy") is None
    assert _score_candidate("rice", "Rice, white, cooked", "SR Legacy") is not None


def test_query_tidak_terkait_tidak_lolos_coverage():
    assert _score_candidate("chicken breast", "Cheddar cheese", "SR Legacy") is None


@patch("src.tools.nutrition_api.requests.get")
def test_get_usda_item_memilih_kandidat_terbaik(mock_get):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "foods": [
                    {
                        "description": "Eggs, Grade A, Large, egg white",
                        "dataType": "Foundation",
                        "foodNutrients": [
                            {"nutrientName": "Energy", "unitName": "KCAL", "value": 52},
                            {"nutrientName": "Protein", "value": 10.9},
                            {"nutrientName": "Total lipid (fat)", "value": 0.2},
                        ],
                    },
                    {
                        "description": "Eggs, Grade A, Large, egg whole",
                        "dataType": "Foundation",
                        "foodNutrients": [
                            {"nutrientName": "Energy", "unitName": "KCAL", "value": 143},
                            {"nutrientName": "Protein", "value": 12.6},
                            {"nutrientName": "Total lipid (fat)", "value": 9.5},
                        ],
                    },
                ]
            }

    mock_get.return_value = FakeResponse()

    result = get_usda_item("egg")

    assert result["found"] is True
    assert result["description"] == "Eggs, Grade A, Large, egg whole"
    assert result["fat"] == 9.5
    assert result["match_confidence"] == "high"
