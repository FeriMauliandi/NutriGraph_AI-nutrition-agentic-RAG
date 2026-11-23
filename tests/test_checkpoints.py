import sqlite3

from src.database.checkpoints import prune_checkpoints


def test_prune_checkpoints_mempertahankan_thread_terbaru(tmp_path):
    db_path = tmp_path / "checkpoints.sqlite"
    connection = sqlite3.connect(db_path)
    connection.execute("CREATE TABLE checkpoints (thread_id TEXT)")
    connection.execute("CREATE TABLE writes (thread_id TEXT)")
    for index in range(5):
        connection.execute("INSERT INTO checkpoints VALUES (?)", (f"thread-{index}",))
        connection.execute("INSERT INTO writes VALUES (?)", (f"thread-{index}",))
    connection.commit()
    connection.close()

    removed = prune_checkpoints(str(db_path), keep_threads=2)

    assert removed == 3
    connection = sqlite3.connect(db_path)
    remaining = {
        row[0] for row in connection.execute("SELECT DISTINCT thread_id FROM checkpoints")
    }
    write_rows = {
        row[0] for row in connection.execute("SELECT DISTINCT thread_id FROM writes")
    }
    connection.close()

    assert remaining == {"thread-3", "thread-4"}
    assert write_rows == remaining
