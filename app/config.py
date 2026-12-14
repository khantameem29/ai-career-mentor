from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    google_api_key: str | None = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or None
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "5"))
    force_offline: bool = os.getenv("OFFLINE_MODE", "").lower() in {"1", "true", "yes"}


settings = Settings()
