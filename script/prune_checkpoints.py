"""Hapus checkpoint thread lama secara manual.

Contoh:
    python script/prune_checkpoints.py --keep 50
"""

import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.config import settings
from src.database.checkpoints import prune_checkpoints


def main() -> None:
    parser = argparse.ArgumentParser(description="Prune LangGraph SQLite checkpoints")
    parser.add_argument(
        "--keep",
        type=int,
        default=settings.CHECKPOINT_KEEP_THREADS,
        help="Jumlah thread terbaru yang dipertahankan",
    )
    parser.add_argument(
        "--db",
        default=settings.CHECKPOINT_DB_PATH,
        help="Lokasi database checkpoint",
    )
    args = parser.parse_args()

    removed = prune_checkpoints(db_path=args.db, keep_threads=args.keep)
    print(f"Selesai. {removed} thread dihapus; {args.keep} thread terbaru dipertahankan.")


if __name__ == "__main__":
    main()
