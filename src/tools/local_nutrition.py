"""Lookup gizi makanan lokal dari `data/nutrition.csv` (nilai per 100 g).

Urutan pencocokan: nama persis -> alias -> fuzzy (hanya untuk salah ketik).
Kecocokan sebagian sengaja TIDAK diterima: "telur" bisa mengenai "Keripik tempe
abadi telur". Bila ragu, kembalikan None supaya pemanggil memakai USDA.
"""

import csv
import logging
import re
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any, Dict, Optional, Tuple

from src.core.config import settings

logger = logging.getLogger(__name__)

LOCAL_SOURCE = "Database lokal"

# Kata keterangan di CSV yang tidak mengubah identitas makanan. "mentah" dan
# "kering" tidak termasuk karena keduanya mengubah nilai gizi per 100 g.
_IGNORED_TOKENS = {"segar", "masakan", "makanan"}

# Nama umum pengguna -> nama di CSV. Isi hanya bila makanannya benar-benar sama.
_ALIASES = {
    "nasi putih": "nasi",
    "nasi merah": "nasi beras merah",
    "rendang": "rendang sapi masakan",
    "rendang daging": "rendang sapi masakan",
    "telur": "telur ayam",
    "telur rebus": "telur ayam",
    "telur ayam rebus": "telur ayam",
    "telur ceplok": "telur ayam ceplok",
    "telur mata sapi": "telur ayam ceplok",
    "telur dadar": "telur ayam dadar",
    "telur asin": "telur bebek telur asin",
    "ayam goreng": "ayam goreng paha",
    "lele goreng": "ikan lele goreng",
    "tempe": "tempe kedelai murni mentah",
    "roti": "roti putih",
    "roti tawar": "roti putih",
    "susu": "susu sapi",
    "pisang": "pisang ambon",
    "jeruk": "jeruk manis",
    "gula": "gula putih",
    "gula pasir": "gula putih",
    "minyak goreng": "minyak kelapa sawit",
    "capcay": "cap cai sayur",
    "cap cay": "cap cai sayur",
}

# Entri CSV yang nilainya untuk bahan kering, padahal orang menyebut nama ini
# untuk bentuk siap santap ("teh" di CSV adalah daun teh: 132 kkal/100 g).
_DRY_ENTRIES = {
    "teh", "mie goreng", "bihun", "makaroni", "vermicelli", "misoa",
    "havermout", "serbuk coklat", "kacang ijo", "kacang merah", "kacang arab",
    "kacang andong",
}


def _normalize(text: str) -> str:
    text = re.sub(r"\([^)]*\)", " ", (text or "").lower())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def _key(text: str) -> str:
    """Kunci pencocokan: tanpa kata keterangan dan tidak peduli urutan kata."""
    tokens = [t for t in _normalize(text).split() if t not in _IGNORED_TOKENS]
    return " ".join(sorted(tokens))


def is_plausible(cal: float, pro: float, fat: float, car: float) -> bool:
    """Cek kalori vs makro (faktor Atwater 4/4/9) dan batas fisik per 100 g."""
    if min(cal, pro, fat, car) < 0 or pro + fat + car > 105 or cal > 905:
        return False
    estimate = 4 * pro + 4 * car + 9 * fat
    return abs(estimate - cal) <= max(15.0, 0.25 * cal)


@lru_cache(maxsize=2)
def _load_index(path: str) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Return (indeks nama persis, indeks kunci); hanya baris yang layak pakai."""
    exact: Dict[str, Dict[str, Any]] = {}
    keyed: Dict[str, Dict[str, Any]] = {}
    rejected = 0
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                name = " ".join((row.get("name") or "").split())
                normalized = _normalize(name)
                try:
                    food = {
                        "name": name,
                        "cal": float(row["calories"]),
                        "pro": float(row["proteins"]),
                        "fat": float(row["fat"]),
                        "car": float(row["carbohydrate"]),
                    }
                except (KeyError, TypeError, ValueError):
                    rejected += 1
                    continue
                if (
                    not normalized
                    or normalized in _DRY_ENTRIES
                    or not is_plausible(food["cal"], food["pro"], food["fat"], food["car"])
                ):
                    rejected += 1
                    continue
                exact.setdefault(normalized, food)
                keyed.setdefault(_key(name), food)
    except OSError as exc:
        logger.warning("Database makanan lokal tidak bisa dibaca: %s", exc)
    logger.info("Database lokal: %s makanan, %s baris dilewati", len(exact), rejected)
    return exact, keyed


def _word_similarity(query: str, key: str) -> float:
    """Kemiripan kata TERBURUK setelah tiap kata dipasangkan.

    Rasio seluruh string menyesatkan: "ikan bakar" tampak mirip "ikan <apa pun>"
    karena kata "ikan" sama. Yang menentukan justru kata yang paling berbeda.
    """
    remaining = key.split()
    worst = 1.0
    for word in query.split():
        ratios = [SequenceMatcher(None, word, other, autojunk=False).ratio() for other in remaining]
        top = max(ratios)
        remaining.pop(ratios.index(top))
        worst = min(worst, top)
    return worst


def best_fuzzy(name: str) -> Tuple[Optional[Dict[str, Any]], float]:
    """Kandidat termirip dengan jumlah kata sama, beserta skornya (0-1)."""
    _, keyed = _load_index(settings.NUTRITION_CSV_PATH)
    query = _key(name)
    words = len(query.split())
    best, best_score = None, 0.0
    for key, food in keyed.items():
        if not words or len(key.split()) != words:
            continue
        score = _word_similarity(query, key)
        if score > best_score:
            best, best_score = food, score
    return best, best_score


def find_local_food(name: str) -> Optional[Dict[str, Any]]:
    """Cari makanan di CSV. Nilai gizi per 100 g; None bila tidak yakin."""
    normalized = _normalize(name)
    if not normalized:
        return None

    exact, keyed = _load_index(settings.NUTRITION_CSV_PATH)
    target = _ALIASES.get(normalized, normalized)
    food, score, confidence = exact.get(target) or keyed.get(_key(target)), 1.0, "high"
    if food is None:
        # Nama yang dikenal tetapi datanya ditolak tidak boleh "lolos" lewat
        # kemiripan dengan makanan lain.
        if normalized in _known_names(settings.NUTRITION_CSV_PATH):
            return None
        food, score = best_fuzzy(normalized)
        confidence = "medium"
        if food is None or score < settings.LOCAL_FUZZY_THRESHOLD:
            return None

    return {
        "found": True,
        "cal": food["cal"],
        "pro": food["pro"],
        "car": food["car"],
        "fat": food["fat"],
        "source": LOCAL_SOURCE,
        "description": food["name"],
        "data_type": "CSV",
        "match_score": round(score, 3),
        "match_confidence": confidence,
    }


@lru_cache(maxsize=2)
def _known_names(path: str) -> frozenset:
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            return frozenset(_normalize(row.get("name") or "") for row in csv.DictReader(handle))
    except OSError:
        return frozenset()
