"""
config.py - Configuration centralisée via pydantic-settings.
"""
from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8",
        case_sensitive=False, extra="ignore",
    )

    # Bluesky
    bluesky_handle: str = Field(default="")
    bluesky_password: str = Field(default="")

    # PostgreSQL
    postgres_db: str = Field(default="thumalien")
    postgres_user: str = Field(default="thumalien")
    postgres_password: str = Field(default="thumalien_secret")
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432)

    # Modèles
    fake_news_model: str = Field(default="distilbert-base-multilingual-cased")
    emotion_model: str = Field(default="j-hartmann/emotion-english-distilroberta-base")
    finetuned_model_path: Path = Field(default=Path("data/models/fake_news_detector"))

    # Pipeline
    default_query: str = Field(default="fake news")
    default_lang: str = Field(default="fr")
    default_limit: int = Field(default=50)
    batch_size: int = Field(default=16)
    max_token_length: int = Field(default=256)

    # Green IT
    codecarbon_project: str = Field(default="thumalien")
    codecarbon_output_dir: Path = Field(default=Path("data/monitoring"))
    codecarbon_country: str = Field(default="FRA")

    # Logging
    log_level: str = Field(default="INFO")
    log_file: Path = Field(default=Path("data/thumalien.log"))

    # Chemins
    data_dir: Path = Field(default=Path("data"))
    models_dir: Path = Field(default=Path("data/models"))
    processed_dir: Path = Field(default=Path("data/processed"))

    @property
    def database_url(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    def create_dirs(self) -> None:
        for d in [self.data_dir, self.models_dir, self.processed_dir,
                  self.codecarbon_output_dir, self.log_file.parent]:
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.create_dirs()
    return s
