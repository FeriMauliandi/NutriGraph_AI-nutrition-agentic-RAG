"""Pilih dan ukur ambang fuzzy match database lokal (offline, tanpa API).

    python script/evaluate_local_lookup.py

Ambang dipilih di data DEV, lalu dilaporkan di data TEST yang terpisah. Salah
cocok lebih buruk daripada tidak cocok (yang tidak cocok masih ke USDA), jadi
dipilih ambang TERTINGGI yang tanpa salah cocok dan masih mempertahankan minimal
95% hasil benar terbaik di DEV.
"""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.config import settings  # noqa: E402
from src.tools.local_nutrition import best_fuzzy, find_local_food  # noqa: E402

# (salah ketik, nama CSV yang benar); None = tidak ada di CSV, harus ditolak.
DEV = [
    ("randang sapi", "Rendang sapi masakan"), ("gado gadoo", "Gado-gado"),
    ("semangkaa", "Semangka"), ("alpokat", "Alpukat segar"),
    ("kankung rebus", "Kangkung rebus"), ("sayur asam", "Sayur asem"),
    ("martabak telor", "Martabak Telur"), ("tempe gorng", "Tempe Goreng"),
    ("nasi udukk", "Nasi Uduk"), ("soto betawii", "Soto betawi masakan"),
    ("mie ayaam", "Mie ayam"), ("bayem rebus", "Bayam rebus"),
    ("pizza", None), ("salmon", None), ("sate ayam", None), ("soto ayam", None),
    ("bubur ayam", None), ("es teh", None), ("kopi susu", None),
    ("roti bakar", None), ("jus mangga", None), ("ikan salmon", None),
    ("nasi kuning", None), ("sup ayam", None), ("ikan tuna", None),
    ("teh", None), ("keripik kentang pedas", None), ("ayam bakar", None),
    ("wortel rebuss", "Wortel rebus"), ("tahu gorenk", "Tahu goreng"),
    ("pempek kapal slam", "Pempek kapal selam"), ("siomai", "Siomay"),
    ("kentangg", "Kentang"), ("nasi gurihh", "Nasi gurih"),
    ("bihun gorengg", "Bihun Goreng"), ("soto bandungg", "Soto bandung masakan"),
    ("martabak manes", "Martabak  manis"), ("cap cai sayurr", "Cap cai sayur"),
    ("burger", None), ("sate kambing", None),
    ("nasi padang", None), ("bubur kacang", None), ("jus jeruk", None),
    ("teh manis", None), ("roti gandum", None), ("ikan bakar", None),
    ("mie rebus", None), ("ayam geprek", None), ("sushi", None),
    ("soto mie", None), ("es jeruk", None), ("kopi", None), 
]
TEST = [
    ("gudegg", "Gudeg"), ("rendank sapi", "Rendang sapi masakan"),
    ("bayam kukuss", "Bayam kukus"), ("wortel kukuss", "Wortel kukus"),
    ("tahu telor", "Tahu telur"), ("soto maduraa", "Soto madura masakan"),
    ("susu kedele", "Susu Kedelai"), ("mangga goleg", "Mangga Golek"),
    ("kangkung tumiss", "Kangkung tumis"), ("ubi cilembuu", "Ubi Cilembu"),
    ("nasi bakar", None), ("nasi kebuli", None), ("ayam kecap", None),
    ("ayam rica", None), ("ikan goreng", None), ("tahu bulat", None),
    ("tempe bacem", None), ("mie tektek", None), ("soto lamongan", None),
    ("susu coklat", None), ("es krim", "Es krim"), ("kentang goreng", None),
    ("donat", None), ("lontong sayur", None), ("sate padang", None),
    ("kopi hitam", None), ("telur gulung", None), ("jus apel", None),
]


def score(cases, threshold):
    settings.LOCAL_FUZZY_THRESHOLD = threshold
    hit = wrong = positives = 0
    for name, expected in cases:
        found = find_local_food(name)
        got = " ".join(found["description"].split()) if found else None
        expected = " ".join(expected.split()) if expected else None
        positives += expected is not None
        if got is not None and got == expected:
            hit += 1
        elif got is not None:
            wrong += 1
    return hit, positives, wrong


def main():
    print("ambang | DEV benar  salah")
    rows = []
    for step in range(75, 100):
        threshold = step / 100
        hit, positives, wrong = score(DEV, threshold)
        print(f"  {threshold:.2f} | {hit}/{positives}       {wrong}")
        rows.append((threshold, hit, wrong))
    clean = [row for row in rows if row[2] == 0]
    best_hit = max(row[1] for row in clean)
    chosen = max(row[0] for row in clean if row[1] >= 0.95 * best_hit)
    print(f"\nAmbang terpilih dari DEV: {chosen}")
    hit, positives, wrong = score(TEST, chosen)
    print(f"TEST: benar {hit}/{positives}, salah cocok {wrong}/{len(TEST)}")
    for name, expected in TEST:
        found = find_local_food(name)
        print(f"  {name:<20} -> {found['description'] if found else '-':<24} "
              f"(harapan: {expected or '-'}; skor {best_fuzzy(name)[1]:.2f})")


if __name__ == "__main__":
    main()
