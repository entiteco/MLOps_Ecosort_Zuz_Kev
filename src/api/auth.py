"""X-API-Key authentication."""

from typing import Annotated

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.api.database import ApiUser, get_db, hash_api_key

# auto_error is disabled so that a missing key always returns 401, as in CONTRACT.md.
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_current_user(
    api_key: Annotated[str | None, Security(api_key_header)],
    db: Annotated[Session, Depends(get_db)],
) -> ApiUser:
    user = None
    if api_key:
        user = db.scalar(
            select(ApiUser).where(
                ApiUser.api_key == hash_api_key(api_key), ApiUser.is_active.is_(True)
            )
        )
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key")
    return user
