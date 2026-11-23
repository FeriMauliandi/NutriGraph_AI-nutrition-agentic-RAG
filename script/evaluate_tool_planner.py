"""Bandingkan LLM tool planner vs lookup deterministik.

Jalankan:
    python script/evaluate_tool_planner.py

Metrik:
- match accuracy: deskripsi USDA cocok dengan pola yang diharapkan
- planner latency: waktu menyusun tool calls (LLM vs nol)
- total latency: planner + lookup USDA
"""

import json
import os
import re
import statistics
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import logging

logging.disable(logging.INFO)

from langchain_core.prompts import ChatPromptTemplate  # noqa: E402

from src.agents.nodes import llm_primary  # noqa: E402
from src.tools.nutrition_api import NUTRITION_TOOLS, usda_food_lookup  # noqa: E402

CASES = [
    {"asli": "nasi goreng", "english": "fried rice", "quantity": 2, "unit": "porsi",
     "expect": r"^(fried rice|rice, fried)", "avoid": r"flour|dessert|cracker"},
    {"asli": "roti bakar", "english": "toasted bread", "quantity": 2, "unit": "lembar",
     "expect": r"bread|toast", "avoid": r"melba|zwieback|shrimp|crumbs"},
    {"asli": "telur", "english": "egg", "quantity": 1, "unit": "butir",
     "expect": r"egg.*whole|whole.*egg", "avoid": r"white|yolk|substitute|dried"},
    {"asli": "tempe", "english": "tempeh", "quantity": 1, "unit": "potong",
     "expect": r"^tempeh\b", "avoid": r"burrito|flax|sesame|ranchero|chip"},
    {"asli": "tahu", "english": "tofu", "quantity": 1, "unit": "potong",
     "expect": r"^tofu\b", "avoid": r"yogurt|dessert|sauce|pudding|imitation"},
    {"asli": "ayam", "english": "chicken", "quantity": 1, "unit": "potong",
     "expect": r"^chicken\b", "avoid": r"nugget|patty|soup|spread|orange|teriyaki"},
    {"asli": "susu", "english": "milk", "quantity": 1, "unit": "gelas",
     "expect": r"^milk\b", "avoid": r"chocolate|condensed|evaporated|buttermilk"},
    {"asli": "pisang", "english": "banana", "quantity": 1, "unit": "buah",
     "expect": r"^bananas?\b", "avoid": r"chips|bread|dried|pudding|baked"},
    {"asli": "apel", "english": "apple", "quantity": 1, "unit": "buah",
     "expect": r"^apples?\b", "avoid": r"juice|pie|sauce|dried|candied"},
    {"asli": "ikan", "english": "fish", "quantity": 1, "unit": "potong",
     "expect": r"^fish\b", "avoid": r"oil|sauce|stick|patty|sandwich|smoked"},
    {"asli": "kentang", "english": "potato", "quantity": 1, "unit": "buah",
     "expect": r"^potato(?:es)?\b", "avoid": r"bread|chips|flour|salad|soup"},
    {"asli": "minyak goreng", "english": "cooking oil", "quantity": 1, "unit": "sdm",
     "expect": r"^(oil|vegetable oil)\b", "avoid": r"fish|essential|plantain|salad|dressing|spray"},
]

PLANNER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Kamu planner pengambilan data gizi. Panggil tool usda_food_lookup "
            "SATU KALI untuk item ini. Gunakan nama Inggris bila ada, sertakan "
            "indonesian_name, quantity, dan unit. Jangan menjawab dengan teks.",
        ),
        ("human", "Item (JSON): {item_json}"),
    ]
)


def args_deterministic(item):
    return {
        "food_name": item["english"],
        "quantity": item["quantity"],
        "unit": item["unit"],
        "indonesian_name": item["asli"],
    }


def args_with_planner(item):
    planner = llm_primary.bind_tools(NUTRITION_TOOLS, tool_choice="usda_food_lookup")
    response = (PLANNER_PROMPT | planner).invoke(
        {"item_json": json.dumps(item, ensure_ascii=False)}
    )
    calls = list(getattr(response, "tool_calls", []) or [])
    if not calls:
        return args_deterministic(item), True
    args = dict(calls[0].get("args") or {})
    return {
        "food_name": str(args.get("food_name") or item["english"]),
        "quantity": item["quantity"],
        "unit": item["unit"],
        "indonesian_name": str(args.get("indonesian_name") or item["asli"]),
    }, False


def run(mode):
    rows = []
    planner_times = []
    total_times = []
    for item in CASES:
        start = time.perf_counter()
        if mode == "planner":
            args, fallback = args_with_planner(item)
        else:
            args, fallback = args_deterministic(item), False
        planner_time = time.perf_counter() - start

        result = json.loads(usda_food_lookup.invoke(args))
        total_time = time.perf_counter() - start

        description = str(result.get("description") or "")
        ok = bool(
            result.get("found")
            and re.search(item["expect"], description, re.IGNORECASE)
            and not re.search(item["avoid"], description, re.IGNORECASE)
        )
        rows.append(
            {
                "item": item["asli"],
                "query": args["food_name"],
                "description": description,
                "ok": ok,
                "confidence": result.get("match_confidence"),
                "fallback": fallback,
            }
        )
        planner_times.append(planner_time)
        total_times.append(total_time)

    return rows, planner_times, total_times


def summarize(name, rows, planner_times, total_times):
    accuracy = sum(row["ok"] for row in rows) / len(rows)
    print(f"\n== {name} ==")
    print(f"match accuracy : {accuracy:.0%} ({sum(r['ok'] for r in rows)}/{len(rows)})")
    print(f"planner mean   : {statistics.mean(planner_times):.2f} s")
    print(f"total mean     : {statistics.mean(total_times):.2f} s")
    for row in rows:
        mark = "OK " if row["ok"] else "BAD"
        extra = " (fallback)" if row["fallback"] else ""
        print(
            f"  {mark} {row['item']:<12} query={row['query']:<18} "
            f"-> {row['description'][:55]}{extra}"
        )
    return accuracy


def main():
    planner_rows, planner_times, planner_total = run("planner")
    det_rows, det_times, det_total = run("deterministic")

    planner_accuracy = summarize(
        "Planner LLM", planner_rows, planner_times, planner_total
    )
    det_accuracy = summarize(
        "Deterministik", det_rows, det_times, det_total
    )

    print("\n== KESIMPULAN ==")
    print(
        f"Selisih akurasi: {(det_accuracy - planner_accuracy) * 100:+.0f} pp | "
        f"hemat waktu planner: {statistics.mean(planner_times):.2f} s/turn"
    )


if __name__ == "__main__":
    main()
