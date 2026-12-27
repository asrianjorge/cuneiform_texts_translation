from datetime import UTC, datetime, timedelta
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from cuneiform.config import Settings
from cuneiform.schemas import Login, Token

bearer = HTTPBearer(
    auto_error=False,
    description="Получите access_token в POST /auth/token и вставьте его в Authorize без префикса Bearer.",
)
ISSUER = "cuneiform-api"


def settings(request: Request) -> Settings:
    return request.app.state.config


def unauthenticated() -> HTTPException:
    return HTTPException(
        401, "Неверные учётные данные или токен", headers={"WWW-Authenticate": "Bearer"}
    )


def issue(login: Login, config: Settings) -> Token:
    user_ok = compare_digest(login.username.encode(), config.admin_user.encode())
    password_ok = compare_digest(
        login.password.get_secret_value().encode(),
        config.admin_password.get_secret_value().encode(),
    )
    if not (user_ok and password_ok):
        raise unauthenticated()
    now = datetime.now(UTC)
    ttl = timedelta(minutes=config.token_minutes)
    token = jwt.encode(
        {"sub": config.admin_user, "iss": ISSUER, "iat": now, "exp": now + ttl},
        config.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )
    return Token(access_token=token, expires_in=int(ttl.total_seconds()))


def require_admin(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    config: Annotated[Settings, Depends(settings)],
) -> None:
    if credentials is None:
        raise unauthenticated()
    try:
        payload = jwt.decode(
            credentials.credentials,
            config.jwt_secret.get_secret_value(),
            algorithms=["HS256"],
            issuer=ISSUER,
            options={"require": ["exp", "iat", "sub", "iss"]},
        )
    except jwt.InvalidTokenError as e:
        raise unauthenticated() from e
    if payload["sub"] != config.admin_user:
        raise HTTPException(403, "Нужны права администратора")
