from pathlib import Path

import psycopg

from app.core.config import settings
def initialize_database() -> None:
    """Create the application database tables from schema.sql."""
    schema_path = Path(__file__).resolve().with_name("schema.sql")
    schema_sql = schema_path.read_text(encoding="utf-8")

    with psycopg.connect(
        settings.database_url,
        connect_timeout= 5
    ) as connection:
        connection.execute(schema_sql)#executes the SQL.
        print("Database schema initialized successfully.")

if __name__ == "__main__":
    initialize_database()