
"""Application configuration, directory paths, and shared logging setup."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

def _resolve_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Application settings
# ---------------------------------------------------------------------------

class Settings(BaseModel):
    """Centralized application configuration."""

    project_name: str = Field(default="IndusMind AI")
    environment: str = Field(default="development")
    log_level: str = Field(default="INFO")

    # LLM configuration
    llm_provider: str = Field(default="ollama")
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="qwen2.5:3b-instruct")
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="")

    # API / CORS configuration
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    cors_allow_credentials: bool = Field(default=False)

    # Project directories
    project_root: Path = Field(default_factory=_resolve_project_root)
    data_dir: Path
    raw_data_dir: Path
    external_dir: Path
    external_manuals_dir: Path
    external_datasets_dir: Path
    processed_dir: Path
    extracted_dir: Path
    tables_dir: Path
    cleaned_dir: Path
    validated_dir: Path
    reports_dir: Path

    # Document processing thresholds
    min_text_length_for_non_empty_page: int = Field(default=20, ge=0)
    scanned_image_char_threshold: int = Field(default=50, ge=0)
    min_table_rows: int = Field(default=1, ge=1)
    min_table_cols: int = Field(default=2, ge=1)

    @field_validator("llm_provider")
    @classmethod
    def validate_llm_provider(cls, value: str) -> str:
        """Ensure a supported LLM provider is selected."""
        value = value.strip().lower()

        if value not in {"ollama", "groq"}:
            raise ValueError(
                "LLM_PROVIDER must be either 'ollama' or 'groq'."
            )

        return value

    @model_validator(mode="after")
    def validate_cors_settings(self) -> "Settings":
        """Disallow wildcard origins when CORS credentials are enabled."""
        if self.cors_allow_credentials and "*" in self.cors_allowed_origins:
            raise ValueError(
                "CORS_ALLOWED_ORIGINS cannot contain '*' when CORS_ALLOW_CREDENTIALS is true."
            )
        return self

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> "Settings":
        """Build application settings from environment variables."""

        root = (project_root or _resolve_project_root()).resolve()

        env_path = root / ".env"

        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)

        def _path(env_key: str, default_rel: str) -> Path:
            raw_val = os.getenv(env_key)

            if not raw_val:
                return (root / default_rel).resolve()

            candidate = Path(raw_val)

            if candidate.is_absolute():
                return candidate.resolve()

            return (root / candidate).resolve()

        data_dir = _path("DATA_DIR", "data")
        external_dir = _path(
            "EXTERNAL_DATA_DIR",
            str(data_dir / "external"),
        )
        processed_dir = _path(
            "PROCESSED_DATA_DIR",
            str(data_dir / "processed"),
        )

        return cls(
            # Application
            project_name=os.getenv("PROJECT_NAME", "IndusMind AI"),
            environment=os.getenv("ENVIRONMENT", "development"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),

            # LLM
            llm_provider=os.getenv("LLM_PROVIDER", "ollama"),
            ollama_base_url=os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434",
            ),
            ollama_model=os.getenv(
                "OLLAMA_MODEL",
                "qwen2.5:3b-instruct",
            ),
            groq_api_key=os.getenv("GROQ_API_KEY", ""),
            groq_model=os.getenv("GROQ_MODEL", ""),

            # API / CORS
            cors_allowed_origins=[
                origin.strip()
                for origin in os.getenv(
                    "CORS_ALLOWED_ORIGINS",
                    "http://localhost:3000,http://127.0.0.1:3000",
                ).split(",")
                if origin.strip()
            ],
            cors_allow_credentials=os.getenv(
                "CORS_ALLOW_CREDENTIALS",
                "false",
            ).strip().lower() in {"1", "true", "yes"},

            # Project paths
            project_root=root,
            data_dir=data_dir,
            raw_data_dir=_path(
                "RAW_DATA_DIR",
                str(data_dir / "raw"),
            ),
            external_dir=external_dir,
            external_manuals_dir=external_dir / "manuals",
            external_datasets_dir=external_dir / "datasets",
            processed_dir=processed_dir,
            extracted_dir=processed_dir / "extracted",
            tables_dir=processed_dir / "tables",
            cleaned_dir=processed_dir / "cleaned",
            validated_dir=processed_dir / "validated",
            reports_dir=_path(
                "REPORTS_DIR",
                str(data_dir / "reports"),
            ),

            # Processing thresholds
            min_text_length_for_non_empty_page=int(
                os.getenv("MIN_TEXT_LENGTH_FOR_NON_EMPTY_PAGE", "20")
            ),
            scanned_image_char_threshold=int(
                os.getenv("SCANNED_IMAGE_CHAR_THRESHOLD", "50")
            ),
            min_table_rows=int(os.getenv("MIN_TABLE_ROWS", "1")),
            min_table_cols=int(os.getenv("MIN_TABLE_COLS", "2")),
        )

    def ensure_directories(self) -> None:
        """Create required data directories if they do not exist."""

        for directory in (
            self.data_dir,
            self.raw_data_dir,
            self.external_manuals_dir,
            self.external_datasets_dir,
            self.extracted_dir,
            self.tables_dir,
            self.cleaned_dir,
            self.validated_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Settings access
# ---------------------------------------------------------------------------

def get_settings(project_root: Path | None = None) -> Settings:
    """Return initialized application settings."""

    return Settings.from_env(project_root=project_root)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(
    name: str,
    log_level: str | None = None,
    log_file: Path | None = None,
) -> logging.Logger:
    """Return a configured logger without duplicate handlers."""

    logger = logging.getLogger(name)

    resolved_level = (
        log_level or os.getenv("LOG_LEVEL", "INFO")
    ).upper()

    level = getattr(logging, resolved_level, logging.INFO)

    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)

        logger.addHandler(stream_handler)

        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)

            file_handler = logging.FileHandler(
                log_file,
                encoding="utf-8",
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)

            logger.addHandler(file_handler)

    logger.propagate = False

    return logger
