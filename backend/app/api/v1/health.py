from fastapi import APIRouter
from pydantic import BaseModel
import psycopg

from app.core.config import settings

router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


@router.get("/health", response_model=HealthResponse, summary="Liveness check")
def health() -> HealthResponse:
    """Confirms that the API process is running."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
    )


@router.get("/health/ready", summary="Readiness and database check")
def readiness() -> dict:
    """Checks whether the API can reach PostgreSQL.

    This does not fail application startup when PostgreSQL is unavailable.
    """
    try:
        with psycopg.connect(settings.database_url, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
        return {"status": "ready", "checks": {"database": "ok"}}
    except Exception:
        return {"status": "not_ready", "checks": {"database": "unavailable"}}
