
from typing import Generator

import psycopg
from psycopg import Connection

from app.core.config import settings


def get_db() -> Generator[Connection, None, None]:
    """
    Provides a PostgreSQL connection to a FastAPI endpoint.

    The connection is automatically closed after the request.
    Transactions are committed on success and rolled back on failure.
    """

    with psycopg.connect( #Establishes a PostgreSQL connection
        settings.database_url,
        connect_timeout=5,
    ) as connection:
        yield connection #Gives the connection to the FastAPI endpoint
