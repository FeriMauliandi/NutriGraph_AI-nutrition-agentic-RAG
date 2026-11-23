import logging
import os
import sqlite3
from typing import Iterable, Optional

from src.core.config import settings

logger = logging.getLogger(__name__)


def prune_checkpoints(
    db_path: Optional[str] = None, keep_threads: Optional[int] = None
) -> int:
    """Hapus thread checkpoint lama agar SQLite tidak tumbuh tanpa batas.

    Checkpoint menyimpan seluruh state percakapan (termasuk pesan), jadi tanpa
    retensi yang eksplisit file bisa membengkak puluhan MB. Fungsi ini menjaga
    `keep_threads` thread terbaru dan menghapus sisanya.

    Returns:
        Jumlah thread yang dihapus.
    """
    path = db_path or settings.CHECKPOINT_DB_PATH
    keep = keep_threads if keep_threads is not None else settings.CHECKPOINT_KEEP_THREADS

    if not path or not os.path.exists(path):
        return 0

    connection = sqlite3.connect(path, timeout=10)
    try:
        rows = connection.execute(
            "SELECT thread_id, MAX(rowid) AS last_row "
            "FROM checkpoints GROUP BY thread_id ORDER BY last_row DESC"
        ).fetchall()
        stale = [thread_id for thread_id, _ in rows[int(keep) :]]
        if not stale:
            return 0

        for thread_id in stale:
            connection.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
            connection.execute(
                "DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,)
            )
        connection.commit()
        try:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.DatabaseError:
            pass
        logger.info("Pruned %s checkpoint thread(s) dari %s", len(stale), path)
        return len(stale)
    except sqlite3.Error as exc:
        logger.warning("Gagal prune checkpoint: %s", exc)
        return 0
    finally:
        connection.close()


def thread_ids(db_path: Optional[str] = None) -> Iterable[str]:
    path = db_path or settings.CHECKPOINT_DB_PATH
    if not os.path.exists(path):
        return []
    connection = sqlite3.connect(path, timeout=10)
    try:
        return [row[0] for row in connection.execute("SELECT DISTINCT thread_id FROM checkpoints")]
    finally:
        connection.close()
