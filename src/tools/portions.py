# File: src/tools/portions.py

import re
from typing import Dict, Tuple

# Berat default per satuan rumah tangga (gram).
UNIT_GRAMS: Dict[str, float] = {
    "gram": 1.0,
    "kg": 1000.0,
    "ml": 1.0,
    "ons": 100.0,
    "liter": 1000.0,
    "sdm": 15.0,
    "sdt": 5.0,
    "gelas": 240.0,
    "cangkir": 240.0,
    "piring": 100.0,
    "porsi": 100.0,
    "mangkuk": 150.0,
    "centong": 100.0,
    "potong": 50.0,
    "butir": 50.0,
    "buah": 100.0,
    "lembar": 30.0,
    "bungkus": 100.0,
    "batang": 50.0,
    "ekor": 50.0,
}

_WEIGHT_UNITS = {"gram", "kg", "ml", "ons", "liter"}

_UNIT_ALIASES = {
    "g": "gram",
    "gr": "gram",
    "gram": "gram",
    "grams": "gram",
    "kg": "kg",
    "kilogram": "kg",
    "ml": "ml",
    "mililiter": "ml",
    "milliliter": "ml",
    "liter": "liter",
    "l": "liter",
    "ons": "ons",
    "sdm": "sdm",
    "sendokmakan": "sdm",
    "tbsp": "sdm",
    "sdt": "sdt",
    "sendokteh": "sdt",
    "tsp": "sdt",
    "gelas": "gelas",
    "cangkir": "cangkir",
    "cup": "cangkir",
    "porsi": "porsi",
    "piring": "piring",
    "mangkuk": "mangkuk",
    "centong": "centong",
    "potong": "potong",
    "piece": "potong",
    "slice": "lembar",
    "slices": "lembar",
    "lembar": "lembar",
    "butir": "butir",
    "biji": "butir",
    "buah": "buah",
    "bungkus": "bungkus",
    "batang": "batang",
    "ekor": "ekor",
}

# Satuan rumah tangga yang beratnya bergantung pada jenis makanan.
# Urutan penting: aturan paling spesifik lebih dulu.
FOOD_UNIT_GRAMS = [
    (
        ("nasi", "rice"),
        {"porsi": 150.0, "piring": 150.0, "mangkuk": 200.0, "centong": 100.0},
    ),
    (
        ("roti", "bread", "toast"),
        {"lembar": 30.0, "potong": 30.0, "porsi": 60.0},
    ),
    (
        ("telur", "egg"),
        {"butir": 50.0, "buah": 50.0, "porsi": 50.0},
    ),
    (
        ("tempe", "tempeh", "tahu", "tofu"),
        {"potong": 50.0, "porsi": 100.0},
    ),
    (
        ("ayam", "chicken", "daging", "beef", "meat", "ikan", "fish", "salmon"),
        {"potong": 80.0, "porsi": 100.0},
    ),
    (
        ("susu", "milk", "jus", "juice", "teh", "tea", "kopi", "coffee", "air", "water"),
        {"gelas": 240.0, "cangkir": 240.0, "porsi": 240.0},
    ),
    (
        ("minyak", "oil"),
        {"sdm": 15.0, "sdt": 5.0, "porsi": 15.0},
    ),
    (
        ("gula", "sugar"),
        {"sdm": 12.0, "sdt": 4.0, "porsi": 12.0},
    ),
    (
        ("sayur", "vegetable"),
        {"porsi": 100.0, "mangkuk": 150.0},
    ),
    (
        ("buah", "fruit", "pisang", "banana", "apel", "apple", "jeruk", "orange"),
        {"buah": 100.0, "porsi": 100.0},
    ),
]

_RE_UNIT = re.compile(r"[^a-z]+")


def normalize_unit(unit: str | None) -> str:
    """Normalisasi satuan ke bentuk kanonik (mis. 'slice' → 'lembar')."""
    text = (unit or "").strip().lower()
    if not text:
        return "porsi"
    compact = _RE_UNIT.sub("", text)
    return _UNIT_ALIASES.get(compact, _UNIT_ALIASES.get(text, "porsi"))


def _grams_per_unit(food_text: str, unit: str) -> float:
    if unit in _WEIGHT_UNITS:
        return UNIT_GRAMS[unit]
    lowered = (food_text or "").lower()
    for keywords, mapping in FOOD_UNIT_GRAMS:
        if any(keyword in lowered for keyword in keywords):
            if unit in mapping:
                return mapping[unit]
            break
    return UNIT_GRAMS.get(unit, 100.0)


def resolve_portion(
    food_text: str,
    quantity: float | None,
    unit: str | None,
    display_name: str = "",
) -> Tuple[float, str, str]:
    """Ubah porsi rumah tangga menjadi gram.

    Returns:
        (grams, normalized_unit, portion_note)
    """
    amount = max(float(quantity or 1.0), 0.01)
    normalized = normalize_unit(unit)
    per_unit = _grams_per_unit(food_text, normalized)
    grams = round(amount * per_unit, 2)
    name = (display_name or food_text or "makanan").strip()

    if normalized in _WEIGHT_UNITS:
        note = f"{amount:g} {normalized} ≈ {grams:g} g"
    else:
        note = (
            f"{amount:g} {normalized} {name} ≈ {grams:g} g "
            f"(asumsi {per_unit:g} g/{normalized})"
        )
    return grams, normalized, note
