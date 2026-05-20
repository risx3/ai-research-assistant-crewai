from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_model: str = "llama3.2"
    embedding_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://localhost:11434"
    web_search_enabled: bool = True
    max_retrieval_docs: int = 5
    chunk_size: int = 512
    chunk_overlap: int = 64
    web_search_max_results: int = 5
    chroma_persist_dir: str = "data/chroma"
    output_dir: str = "output"
    documents_dir: str = "data/documents"


settings = Settings()


def ensure_dirs() -> None:
    for d in [settings.chroma_persist_dir, settings.output_dir, settings.documents_dir]:
        Path(d).mkdir(parents=True, exist_ok=True)
