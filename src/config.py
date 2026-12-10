"""Central configuration using pydantic-settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Workspace Root
ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # SEC EDGAR Requirements
    SEC_USER_AGENT_EMAIL: str = Field(
        default="research.analyst@financial-platform.internal",
        description="User-Agent email for SEC EDGAR 10 req/s compliance",
    )

    # Database (PostgreSQL + pgvector)
    DATABASE_URL: str = Field(
        default="postgresql+psycopg://fin_nexus:fin_nexus_dev@localhost:5432/fin_nexus",
        description="SQLAlchemy PostgreSQL connection URI",
    )

    # API Keys & LLM Provider Configuration
    FRED_API_KEY: Optional[str] = Field(default=None)
    OPENAI_API_KEY: Optional[str] = Field(default=None)
    ANTHROPIC_API_KEY: Optional[str] = Field(default=None)
    GEMINI_API_KEY: Optional[str] = Field(default=None)
    GROQ_API_KEY: Optional[str] = Field(default=None)
    HF_TOKEN: Optional[str] = Field(default=None)
    LLM_PROVIDER: str = Field(default="ollama", description="openai | anthropic | gemini | groq | ollama")
    LLM_MODEL: str = Field(default="llama3.2:latest")
    OLLAMA_BASE_URL: str = Field(default="http://127.0.0.1:11434")

    # Model IDs & Lightweight Runtime Backends
    EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"
    EMBEDDING_BACKEND: str = Field(default="auto", description="auto | torch | hf_api")
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    RERANKER_BACKEND: str = Field(default="auto", description="auto | onnx | torch | none")
    SENTIMENT_MODEL: str = "ProsusAI/finbert"

    # Production API Security Controls
    CORS_ORIGINS: str = Field(default="*", description="Comma-separated allowed CORS origins")
    ADMIN_REINDEX_TOKEN: Optional[str] = Field(default=None, description="Required X-Admin-Token for /admin/reindex when set")

    # Reproducibility & Devices
    SEED: int = 42
    DEVICE: str = "cuda" if os.environ.get("FORCE_CPU") != "1" else "cpu"
    LOG_LEVEL: str = "INFO"

    # Directory Paths
    DATA_DIR: Path = ROOT_DIR / "data"
    RAW_DIR: Path = ROOT_DIR / "data" / "raw"
    EDGAR_RAW_DIR: Path = ROOT_DIR / "data" / "raw" / "edgar"
    MARKET_RAW_DIR: Path = ROOT_DIR / "data" / "raw" / "market"
    MACRO_RAW_DIR: Path = ROOT_DIR / "data" / "raw" / "macro"
    ENTITIES_RAW_DIR: Path = ROOT_DIR / "data" / "raw" / "entities"
    PROCESSED_DIR: Path = ROOT_DIR / "data" / "processed"
    BITVECDB_DATA_DIR: Path = ROOT_DIR / "data" / "bitvecdb"
    BENCHMARKS_DIR: Path = ROOT_DIR / "data" / "benchmarks"
    SPLITS_DIR: Path = ROOT_DIR / "data" / "splits"
    LOGS_DIR: Path = ROOT_DIR / "logs"

    # Retrieval Backend Selection ("pgvector" | "bitvecdb" | "dual")
    RETRIEVAL_BACKEND: str = Field(default="pgvector", description="Active default retrieval backend")

    # Ingestion & Retrieval Hyperparameters
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    BM25_K1: float = 1.5
    BM25_B: float = 0.75
    RRF_K: int = 60
    TOP_K_CANDIDATES: int = 50
    TOP_K_FINAL: int = 10
    LINKER_THRESHOLD: float = 0.70


# Global singleton settings
settings = Settings()
