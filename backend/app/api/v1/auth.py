import psycopg

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from psycopg import Connection

from app.core.dependencies import get_current_user
from app.core.security import (
    create_access_token,
    hash_password,
    verify_password,
)
from app.db.session import get_db
from app.repositories.users import (
    create_user,
    get_user_by_email,
)
from app.schemas.auth import (
    TokenResponse,
    UserPublic,
    UserRegister,
)


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)


@router.post(
    "/register",
    response_model=UserPublic,
    status_code=status.HTTP_201_CREATED,
)
def register(
    payload: UserRegister,
    connection: Connection = Depends(get_db),
):
    """Register a new user."""

    existing_user = get_user_by_email(
        connection,
        str(payload.email),
    )

    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    password_hash = hash_password(payload.password)

    try:
        user = create_user(
            connection=connection,
            name=payload.name,
            email=str(payload.email),
            password_hash=password_hash,
        )

    except psycopg.errors.UniqueViolation:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    return UserPublic.model_validate(user)


@router.post(
    "/login",
    response_model=TokenResponse,
)
def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    connection: Connection = Depends(get_db),
):
    """Authenticate a user and return a JWT access token."""

    user = get_user_by_email(
        connection,
        form_data.username,
    )

    if user is None or not verify_password(
        form_data.password,
        user["password_hash"],
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user["is_active"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account has been deactivated.",
        )

    access_token = create_access_token(
        subject=user["id"],
    )

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
    )


@router.get(
    "/me",
    response_model=UserPublic,
)
def get_my_profile(
    current_user: dict = Depends(get_current_user),
):
    """Return the profile of the currently authenticated user."""

    return UserPublic.model_validate(current_user)