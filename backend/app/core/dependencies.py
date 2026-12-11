import jwt

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from psycopg import Connection

from app.core.config import settings
from app.db.session import get_db
from app.repositories.users import get_user_by_id


oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl=f"{settings.api_v1_prefix}/auth/login"
)


def get_current_user(
    token: str = Depends(oauth2_scheme),
    connection: Connection = Depends(get_db),
) -> dict:
    """Validate the JWT and retrieve the authenticated user."""

    unauthorized_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
        )

        user_id = payload.get("sub")

        if not user_id:
            raise unauthorized_exception

    except jwt.InvalidTokenError:
        raise unauthorized_exception

    user = get_user_by_id(connection, user_id)

    if user is None:
        raise unauthorized_exception

    if not user["is_active"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account has been deactivated.",
        )

    return user