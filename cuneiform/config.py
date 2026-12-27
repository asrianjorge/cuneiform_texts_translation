from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "sqlite:///./cuneiform.db"
    jwt_secret: SecretStr = Field(min_length=32)
    admin_user: str = Field(default="researcher", min_length=1)
    admin_password: SecretStr = Field(min_length=12)
    artifacts_dir: Path = Path("artifacts")
    token_minutes: int = Field(default=30, gt=0, le=1440)
