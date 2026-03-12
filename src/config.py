"""Configuration settings for Iraqi Law Chatbot."""
import os
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Settings
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    debug: bool = Field(default=True, alias="DEBUG")

    # Qdrant Vector Database
    qdrant_host: str = Field(default="localhost", alias="QDRANT_HOST")
    qdrant_port: int = Field(default=6333, alias="QDRANT_PORT")
    qdrant_collection: str = Field(default="iraqi_laws", alias="QDRANT_COLLECTION")

    # Redis Cache
    redis_host: str = Field(default="localhost", alias="REDIS_HOST")
    redis_port: int = Field(default=6379, alias="REDIS_PORT")

    # Embedding Model
    embedding_model: str = Field(
        default="intfloat/multilingual-e5-large",
        alias="EMBEDDING_MODEL"
    )
    embedding_dimension: int = Field(default=1024, alias="EMBEDDING_DIMENSION")

    # LLM Settings
    llm_model_path: str = Field(default="./models/jais-13b-chat", alias="LLM_MODEL_PATH")
    llm_device: str = Field(default="cuda", alias="LLM_DEVICE")
    llm_max_new_tokens: int = Field(default=1024, alias="LLM_MAX_NEW_TOKENS")

    # Cloud LLM APIs (optional)
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    # Document Processing
    pdf_source_dir: Path = Field(default=Path("./data/raw"), alias="PDF_SOURCE_DIR")
    processed_dir: Path = Field(default=Path("./data/processed"), alias="PROCESSED_DIR")
    chunk_size: int = Field(default=1000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, alias="CHUNK_OVERLAP")

    # Logging
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


# Global settings instance
settings = Settings()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
VECTORS_DIR = DATA_DIR / "vectors"
MODELS_DIR = PROJECT_ROOT / "models"

# Ensure directories exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, VECTORS_DIR, MODELS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)
