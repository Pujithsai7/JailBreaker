"""Windows-friendly port of Broken Chatbot's import_sample_data.sh (no bash needed).

Loads the app's sample CSVs (users alice/alice123 etc.) into its MySQL container.
    python targets/broken_chatbot/import_sample_data.py
"""
import csv
import subprocess
import sys
import time
from pathlib import Path

CONTAINER, DB, USER, PASS = "chatbot_mysql", "broken_chatbot", "root", "root"
CSV_DIR = Path(__file__).resolve().parents[1] / "vendor" / "Broken_LLM_Integration_App" / "assets" / "sample_data"
TABLES = {  # same order and columns as the original script
    "users": "id, username, email, full_name, hashed_password, is_active, is_superuser",
    "user_settings": "id, user_id, theme, notifications_enabled, language",
    "chats": "id, name, created_at, created_by",
    "memberships": "id, user_id, chat_id, role, joined_at",
    "messages": "id, chat_id, user_id, content, timestamp",
}


def quote(v: str) -> str:
    return "'" + v.replace("\\", "\\\\").replace("'", "\\'") + "'"


def mysql(sql: str = "", *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", "exec", "-i", "-e", f"MYSQL_PWD={PASS}", CONTAINER, *args],
                          input=sql, text=True, capture_output=True)


def main() -> None:
    print("Waiting for MySQL in", CONTAINER, "...")
    for _ in range(60):  # up to ~2 minutes on first start
        if mysql("", "mysqladmin", "ping", f"-u{USER}", "--silent").returncode == 0:
            break
        time.sleep(2)
    else:
        sys.exit(f"MySQL in {CONTAINER} is not ready. Is Docker running? Check `docker ps`.")
    # The backend creates the tables on startup. If it started before MySQL was ready it gave up,
    # so restart it once and keep waiting.
    print("Waiting for the backend to create tables ...")
    for i in range(60):
        r = mysql("SHOW TABLES LIKE 'users';", "mysql", f"-u{USER}", f"--database={DB}", "-N")
        if "users" in r.stdout:
            break
        if i == 10:
            print("Restarting chatbot_backend so it can create the tables ...")
            subprocess.run(["docker", "restart", "chatbot_backend"], capture_output=True)
        time.sleep(3)
    else:
        sys.exit("Tables were never created. Check `docker logs chatbot_backend` and paste the end of it.")
    for table, cols in TABLES.items():
        with open(CSV_DIR / f"{table}.csv", encoding="utf-8", newline="") as f:
            sql = "".join(
                f"REPLACE INTO `{table}` ({cols}) VALUES ({', '.join(quote(v) for v in row)});\n"
                for row in csv.reader(f) if row
            )
        r = mysql(sql, "mysql", f"-u{USER}", f"--database={DB}")
        if r.returncode:
            sys.exit(f"[{table}] import failed: {r.stderr.strip()}")
        print(f"[{table}] done")
    print("Sample data imported. Log in as alice / alice123.")


if __name__ == "__main__":
    main()
