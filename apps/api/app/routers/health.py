from __future__ import annotations

from fastapi import APIRouter

from apps.api.app.schemas.common import APIResponse
from shared.config import settings
from shared.db.session import check_database_connection


router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=APIResponse)
def get_health() -> APIResponse:
    db_ok, db_message = check_database_connection()
    managed_paths = {str(path): path.exists() for path in settings.managed_directories}
    return APIResponse(
        data={
            "app_name": settings.app_name,
            "environment": settings.app_env,
            "database": {"ok": db_ok, "message": db_message},
            "managed_paths": managed_paths,
        }
    )
