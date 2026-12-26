import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import requests
from langchain_core.tools import tool

from src.core.config import settings
from src.tools.local_nutrition import LOCAL_SOURCE, find_local_food
from src.tools.portions import resolve_portion

logger = logging.getLogger(__name__)

USDA_SEARCH_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"
USDA_BASIS_NOTE = "nilai USDA per 100 g"
LOCAL_BASIS_NOTE = "nilai database lokal per 100 g"

# Label sumber yang ditampilkan ke pengguna.
SOURCE_LABELS = {
    "USDA": "USDA FoodData Central API",
    LOCAL_SOURCE: "Database makanan lokal (nutrition.csv)",
}

# ---------------------------------------------------------------------------
# Pencocokan kandidat USDA
# ---------------------------------------------------------------------------
_GENERIC_TOKENS = {
    "a", "an", "and", "or", "of", "in", "with", "without", "added", "raw",
    "cooked", "fresh", "frozen", "unprepared", "prepared", "grade", "large",
    "medium", "small", "nfs", "ns", "commercially", "as", "to",
}

# Istilah yang membuat kandidat tidak cocok untuk kategori tertentu.
_NEGATIVE_BY_CATEGORY: Dict[str, Set[str]] = {
    "egg": {"white", "yolk", "albumen", "dried", "powder", "substitute", "bagel", "salad", "sandwich", "roll", "noodle", "custard", "nog", "beverage"},
    "milk": {"buttermilk", "sour", "condensed", "evaporated", "powder", "dry", "chocolate"},
    "rice": {"flour", "bran", "cracker", "cake", "pudding"},
    "bread": {"crumb", "stuffing", "pudding", "dressing", "melba", "shrimp", "anisette", "zwieback", "rusk"},
    "chicken": {"nugget", "patty", "canned", "spread", "noodle", "soup", "orange", "teriyaki", "sweet", "sour", "roll"},
    "beef": {"canned", "corned", "dried", "jerky"},
    "fish": {"oil", "sauce", "stick", "patty", "sandwich", "soup", "canned", "smoked", "broth", "curry"},
    "coffee": {"instant", "powder", "creamer"},
    "oil": {"fish", "essential", "plantain", "cooked", "salad", "dressing", "fried", "spray", "asparagus", "broccoli", "cabbage", "carrot"},
    "tofu": {"yogurt", "dessert", "sauce", "pudding", "imitation"},
    "potato": {"bread", "chip", "flour", "salad", "soup", "patty", "pancake", "gnocchi"},
    "banana": {"baked", "chip", "bread", "pudding", "dried", "frozen"},
    "apple": {"candied", "dried", "juice", "pie", "sauce", "frozen", "canned"},
    "tempeh": {"burrito", "flax", "sesame", "ranchero", "chip"},
}

_GENERAL_NEGATIVE = {
    "infant", "baby", "imitation", "substitute", "dehydrated", "dried",
    "powder", "flour", "concentrate", "extract",
}

_POSITIVE_BY_CATEGORY: Dict[str, Set[str]] = {
    "egg": {"whole"},
    "rice": {"cooked"},
    "milk": {"fluid"},
    "bread": {"bread"},
    "tofu": {"tofu"},
    "potato": {"potato"},
    "banana": {"banana"},
    "apple": {"apple"},
    "oil": {"oil"},
    "fish": {"fish"},
    "chicken": {"chicken"},
    "tempeh": {"tempeh"},
}

_CATEGORY_KEYWORDS: Dict[str, Set[str]] = {
    "egg": {"egg", "telur"},
    "milk": {"milk", "susu"},
    "rice": {"rice", "nasi"},
    "bread": {"bread", "toast", "roti"},
    "chicken": {"chicken", "ayam"},
    "beef": {"beef", "daging"},
    "fish": {"fish", "ikan", "salmon"},
    "coffee": {"coffee", "kopi"},
    "oil": {"oil", "minyak"},
    "tofu": {"tofu", "tahu"},
    "potato": {"potato", "kentang"},
    "banana": {"banana", "pisang"},
    "apple": {"apple", "apel"},
    "tempeh": {"tempeh", "tempe"},
}

_DATA_TYPE_BONUS = {
    "Foundation": 3.0,
    "SR Legacy": 2.0,
    "Survey (FNDDS)": 1.0,
    "Branded": 0.0,
}

# Hint query USDA untuk nama Indonesia yang umum, agar hasil lebih tepat.
_USDA_QUERY_HINTS = {
    "roti bakar": "toasted white bread",
    "roti": "white bread",
    "nasi": "cooked white rice",
    "nasi putih": "cooked white rice",
    "nasi goreng": "fried rice",
    "telur": "whole egg",
    "telur rebus": "hard boiled egg",
    "tempe": "tempeh",
    "tahu": "tofu",
    "ayam": "chicken",
    "daging sapi": "beef",
    "ikan": "fish",
    "susu": "milk",
    "pisang": "banana",
    "apel": "apple",
    "jeruk": "orange",
    "kentang": "potato",
    "ubi": "sweet potato",
    "minyak goreng": "vegetable oil",
    "minyak": "vegetable oil",
}


def _nutrient_value(
    nutrients: List[Dict[str, Any]], names: set[str], unit: Optional[str] = None
) -> Optional[float]:
    for nutrient in nutrients:
        if nutrient.get("nutrientName") not in names:
            continue
        if unit and nutrient.get("unitName") != unit:
            continue
        try:
            return float(nutrient.get("value") or 0)
        except (TypeError, ValueError):
            return 0.0
    return None


def _norm_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _stem(token: str) -> str:
    for suffix in ("es", "s"):
        if len(token) > 3 and token.endswith(suffix):
            token = token[: -len(suffix)]
            break
    if len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    return token


def _tokenize(text: str) -> Set[str]:
    return {
        _stem(token)
        for token in _norm_text(text).split()
        if len(token) > 1 and token not in _GENERIC_TOKENS
    }


def _category_of(query: str) -> Optional[str]:
    tokens = set(_norm_text(query).split())
    for category, keywords in _CATEGORY_KEYWORDS.items():
        if tokens & keywords:
            return category
    return None


def _score_candidate(
    query: str, description: str, data_type: str
) -> Optional[Tuple[float, float]]:
    """Nilai kecocokan kandidat USDA. Return (score, coverage) atau None."""
    query_tokens = _tokenize(query)
    desc_tokens = _tokenize(description)
    if not query_tokens or not desc_tokens:
        return None

    matched = query_tokens & desc_tokens
    coverage = len(matched) / len(query_tokens)
    if coverage < 0.5:
        return None

    category = _category_of(query)
    category_negatives = {_stem(term) for term in _NEGATIVE_BY_CATEGORY.get(category, set())}
    for term in category_negatives:
        if term not in query_tokens and term in desc_tokens:
            # Kandidat seperti "egg white" untuk query "egg" langsung ditolak.
            return None

    score = 10.0 * coverage

    normalized_description = _norm_text(description)
    if _norm_text(query) and _norm_text(query) in normalized_description:
        score += 4.0

    description_head = _norm_text(description).split()
    query_head = _norm_text(query).split()
    if description_head and query_head:
        if query_head[0] in description_head[:2]:
            score += 2.0
        elif query_head[0] not in description_head[:3]:
            score -= 2.0

    score += _DATA_TYPE_BONUS.get(data_type, 0.0)

    positives = {_stem(term) for term in _POSITIVE_BY_CATEGORY.get(category, set())}
    score += min(4.0, 2.0 * len(positives & desc_tokens))

    for term in {_stem(term) for term in _GENERAL_NEGATIVE}:
        if term not in query_tokens and term in desc_tokens:
            score -= 4.0

    extra_tokens = max(0, len(desc_tokens) - len(query_tokens) - 1)
    score -= min(3.0, 0.1 * extra_tokens)
    return score, coverage


def _confidence(score: float, coverage: float) -> str:
    if coverage >= 0.99 and score >= 12.0:
        return "high"
    if coverage >= 0.75:
        return "medium"
    return "low"


def get_usda_item(item_name: str) -> Dict[str, Any]:
    """Cari satu item di USDA dan pilih kandidat dengan skor terbaik.

    Semua kandidat dinilai berdasarkan kelengkapan kata kunci, tipe data,
    panjang deskripsi, dan istilah yang tidak diinginkan (mis. "egg white"
    untuk query "egg"). Nilai gizi dikembalikan per 100 g.
    """
    api_key = settings.USDA_API_KEY
    if not api_key:
        return {"found": False, "error": "USDA_API_KEY belum diatur"}

    params = {
        "api_key": api_key,
        "query": item_name,
        "pageSize": 10,
    }

    last_error: Optional[str] = None
    for attempt in range(2):
        try:
            response = requests.get(USDA_SEARCH_URL, params=params, timeout=10)
            response.raise_for_status()
            foods = response.json().get("foods") or []

            best: Optional[Tuple[float, float, Dict[str, Any]]] = None
            for food in foods:
                description = str(food.get("description") or "")
                data_type = str(food.get("dataType") or "")
                scored = _score_candidate(item_name, description, data_type)
                if scored is None:
                    continue
                score, coverage = scored
                if best is None or score > best[0]:
                    best = (score, coverage, food)

            if best is None:
                return {"found": False, "error": "Item tidak ditemukan di USDA"}

            score, coverage, food = best
            nutrients = food.get("foodNutrients") or []
            calories = _nutrient_value(nutrients, {"Energy"}, unit="KCAL")
            protein = _nutrient_value(nutrients, {"Protein"})
            carbs = _nutrient_value(nutrients, {"Carbohydrate, by difference"})
            fat = _nutrient_value(nutrients, {"Total lipid (fat)", "Total fat", "Fat"})

            return {
                "found": True,
                "cal": calories or 0.0,
                "pro": protein or 0.0,
                "car": carbs or 0.0,
                "fat": fat,
                "source": "USDA",
                "description": food.get("description", ""),
                "data_type": food.get("dataType", ""),
                "match_score": round(score, 2),
                "match_confidence": _confidence(score, coverage),
                "basis": USDA_BASIS_NOTE,
            }
        except requests.exceptions.Timeout as exc:
            last_error = f"timeout: {exc}"
            logger.warning("USDA API timeout untuk '%s' (percobaan %s)", item_name, attempt + 1)
        except requests.exceptions.RequestException as exc:
            last_error = f"request error: {exc}"
            logger.warning("USDA API error untuk '%s': %s", item_name, exc)
        except Exception as exc:  # pragma: no cover - defensive
            last_error = f"unexpected error: {exc}"
            logger.exception("Error tak terduga saat memproses USDA untuk '%s'", item_name)
        time.sleep(0.5 * (attempt + 1))

    return {"found": False, "error": last_error or "USDA request gagal"}


def _query_candidates(food_name: str, indonesian_name: str) -> List[str]:
    hint = _USDA_QUERY_HINTS.get(indonesian_name.strip().lower())
    candidates = [food_name, hint or "", indonesian_name]
    return list(
        dict.fromkeys(
            name.strip() for name in candidates if name and name.strip()
        )
    )


@tool
def usda_food_lookup(
    food_name: str,
    quantity: float = 1.0,
    unit: str = "",
    indonesian_name: str = "",
) -> str:
    """Cari data nutrisi satu makanan di USDA FoodData Central.

    Gunakan nama makanan berbahasa Inggris bila tersedia. `unit` mendukung
    satuan rumah tangga (porsi, piring, lembar, butir, potong, gelas, sdm, sdt)
    atau berat eksplisit (gram, kg, ml). Kembalikan JSON berisi kalori, protein,
    karbohidrat, lemak, gram, dan catatan asumsi porsi.
    """
    quantity = max(float(quantity or 1.0), 0.01)
    display_name = (indonesian_name or food_name or "").strip()
    grams, normalized_unit, portion_note = resolve_portion(
        f"{display_name} {food_name}", quantity, unit, display_name
    )

    result: Dict[str, Any] = {"found": False}
    used_query = ""
    best_score = float("-inf")
    for candidate in _query_candidates(food_name, indonesian_name):
        current = get_usda_item(candidate)
        if not current.get("found"):
            continue
        score = float(current.get("match_score") or 0.0)
        if score > best_score:
            result, used_query, best_score = current, candidate, score
        if current.get("match_confidence") == "high":
            break

    factor = grams / 100.0
    if result.get("found"):
        fat = result.get("fat")
        return json.dumps(
            {
                "item": display_name,
                "query": used_query,
                "quantity": quantity,
                "unit": normalized_unit,
                "grams": grams,
                "portion_note": portion_note,
                "found": True,
                "cal": round(float(result["cal"]) * factor, 2),
                "pro": round(float(result["pro"]) * factor, 2),
                "car": round(float(result["car"]) * factor, 2),
                "fat": round(float(fat) * factor, 2) if fat is not None else None,
                "source": "USDA",
                "description": result.get("description", ""),
                "data_type": result.get("data_type", ""),
                "match_score": result.get("match_score"),
                "match_confidence": result.get("match_confidence"),
                "basis": f"{USDA_BASIS_NOTE}; {portion_note}",
            },
            ensure_ascii=False,
        )

    return json.dumps(
        {
            "item": display_name,
            "query": used_query or (food_name or indonesian_name),
            "quantity": quantity,
            "unit": normalized_unit,
            "grams": grams,
            "portion_note": portion_note,
            "found": False,
            "cal": 0.0,
            "pro": 0.0,
            "car": 0.0,
            "fat": None,
            "source": "USDA",
            "error": result.get("error", "Tidak ditemukan"),
            "basis": f"{USDA_BASIS_NOTE}; {portion_note}",
        },
        ensure_ascii=False,
    )


@tool
def nutrition_lookup(
    food_name: str,
    quantity: float = 1.0,
    unit: str = "",
    indonesian_name: str = "",
) -> str:
    """Cari gizi satu makanan: database lokal dulu, USDA hanya bila tidak ada.

    Semua nilai satu item berasal dari satu sumber (tidak dirata-rata), karena
    bahan dan cara masak antar-database bisa berbeda. Format JSON sama dengan
    `usda_food_lookup`.
    """
    local = find_local_food(indonesian_name or food_name)
    if local is None:
        return usda_food_lookup.invoke(
            {
                "food_name": food_name,
                "quantity": quantity,
                "unit": unit,
                "indonesian_name": indonesian_name,
            }
        )

    quantity = max(float(quantity or 1.0), 0.01)
    display_name = (indonesian_name or food_name).strip()
    grams, normalized_unit, portion_note = resolve_portion(
        f"{display_name} {food_name}", quantity, unit, display_name
    )
    factor = grams / 100.0
    return json.dumps(
        {
            **local,
            "item": display_name,
            "query": display_name,
            "quantity": quantity,
            "unit": normalized_unit,
            "grams": grams,
            "portion_note": portion_note,
            **{key: round(local[key] * factor, 2) for key in ("cal", "pro", "car", "fat")},
            "basis": f"{LOCAL_BASIS_NOTE}; {portion_note}",
        },
        ensure_ascii=False,
    )


def nutrition_source_labels(results: List[Dict[str, Any]]) -> List[str]:
    """Sumber yang benar-benar dipakai, tanpa duplikat."""
    return list(
        dict.fromkeys(
            SOURCE_LABELS.get(str(r.get("source")), str(r.get("source") or "USDA"))
            for r in results
            if r.get("found")
        )
    )


NUTRITION_TOOLS = [usda_food_lookup]


def _format_item_label(result: Dict[str, Any]) -> str:
    name = result.get("item") or result.get("query") or "makanan"
    quantity = float(result.get("quantity", 1) or 1)
    unit = str(result.get("unit") or "").strip()
    if unit:
        label = f"{quantity:g} {unit} {name}"
    elif quantity > 1:
        label = f"{quantity:g}x {name}"
    else:
        label = str(name)
    grams = result.get("grams")
    if grams:
        label = f"{label} ({float(grams):g} g)"
    return label


def summarize_nutrition_results(
    results: List[Dict[str, Any]], item_count: Optional[int] = None
) -> Dict[str, Any]:
    """Gabungkan hasil tool menjadi ringkasan + data terstruktur."""
    total_calories = sum(float(r.get("cal") or 0) for r in results)
    total_protein = sum(float(r.get("pro") or 0) for r in results)
    total_carbs = sum(float(r.get("car") or 0) for r in results)
    fat_values = [
        float(result["fat"])
        for result in results
        if result.get("fat") is not None
    ]
    total_fat = round(sum(fat_values), 2) if fat_values else None
    total_grams = round(
        sum(float(r.get("grams") or 0) for r in results if r.get("grams")), 2
    )

    labels: List[str] = []
    found_count = 0
    failed_items: List[str] = []
    fat_missing_items: List[str] = []
    portion_notes: List[str] = []
    for result in results:
        label = _format_item_label(result)
        if result.get("portion_note"):
            portion_notes.append(str(result["portion_note"]))
        if result.get("found"):
            found_count += 1
            labels.append(
                f"{label} ({float(result.get('cal') or 0):.1f} kkal dari "
                f"{result.get('source', 'USDA')})"
            )
            if result.get("fat") is None:
                fat_missing_items.append(label)
        else:
            failed_items.append(result.get("item") or result.get("query") or "makanan")
            labels.append(f"{label} (Tidak ditemukan)")

    if total_fat is None:
        fat_text = "Lemak tidak tersedia (data sumber tidak lengkap)"
    elif fat_missing_items:
        fat_text = (
            f"{total_fat:.1f}g Lemak "
            f"(tidak tersedia untuk: {', '.join(fat_missing_items)})"
        )
    else:
        fat_text = f"{total_fat:.1f}g Lemak"

    count = item_count if item_count is not None else len(results)
    summary_text = (
        f"Data diekstraksi untuk {count} item. "
        f"Status: {', '.join(labels) if labels else 'Tidak ada item'}. "
        f"Estimasi Total: {total_calories:.1f} Kalori, "
        f"{total_protein:.1f}g Protein, {total_carbs:.1f}g Karbohidrat, "
        f"{fat_text}. "
        "Catatan basis: nilai sumber per 100 g."
    )

    return {
        "summary": summary_text,
        "items": results,
        "total_calories": round(total_calories, 2),
        "total_protein": round(total_protein, 2),
        "total_carbs": round(total_carbs, 2),
        "total_fat": total_fat,
        "total_grams": total_grams,
        "portion_notes": list(dict.fromkeys(portion_notes)),
        "found_count": found_count,
        "failed_count": len(failed_items),
        "failed_items": failed_items,
        "fat_missing_items": fat_missing_items,
    }


def fetch_combined_nutrition_data(items_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Path non-graph (dipakai test/backward compatibility)."""
    logger.info("Mencari nutrisi untuk %s item", len(items_data))
    results: List[Dict[str, Any]] = []

    for item_dict in items_data:
        if isinstance(item_dict, str):
            name_asli = item_dict
            name_english = item_dict
            quantity = 1.0
            unit = ""
        else:
            name_asli = item_dict.get("asli", "")
            name_english = item_dict.get("english", "")
            quantity = max(float(item_dict.get("quantity", 1) or 1), 0.01)
            unit = str(item_dict.get("unit") or "")

        raw = nutrition_lookup.invoke(
            {
                "food_name": name_english or name_asli,
                "quantity": quantity,
                "unit": unit,
                "indonesian_name": name_asli,
            }
        )
        results.append(json.loads(raw))

    return summarize_nutrition_results(results, item_count=len(items_data))
