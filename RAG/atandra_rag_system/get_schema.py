import os

import psycopg2


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if value is None or not str(value).strip():
        raise RuntimeError(f"Missing required environment variable: {name}")
    return str(value).strip()


conn = psycopg2.connect(
    host=_required_env("PGHOST"),
    port=int(os.getenv("PGPORT", "5432")),
    dbname=_required_env("PGDATABASE"),
    user=_required_env("PGUSER"),
    password=_required_env("PGPASSWORD"),
)
cur = conn.cursor()

tables = ['oans', 'oan_items', 'oan_payments', 'oan_clearances', 'oan_item_clearances']
schema = 'masterdb'

for t in tables:
    cur.execute(f"SELECT column_name FROM information_schema.columns WHERE table_schema='{schema}' AND table_name='{t}'")
    cols = [r[0] for r in cur.fetchall()]
    print(f"{t}: {', '.join(cols)}")

cur.close()
conn.close()
