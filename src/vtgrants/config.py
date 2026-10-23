"""Runtime settings. Secrets and contact info come from the environment / .env, never code."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _path(env: str, default: Path) -> Path:
    v = os.getenv(env)
    return Path(v).expanduser() if v else default


@dataclass
class Settings:
    contact_email: str = field(default_factory=lambda: os.getenv("VTGRANTS_CONTACT_EMAIL", ""))
    openalex_api_key: str = field(default_factory=lambda: os.getenv("OPENALEX_API_KEY", ""))
    anthropic_model: str = field(default_factory=lambda: os.getenv("VTGRANTS_RERANK_MODEL", "claude-opus-5"))
    embed_model: str = field(default_factory=lambda: os.getenv("VTGRANTS_EMBED_MODEL", "arc:Qwen3-Embedding-4B"))
    # lexical channel blended with the dense one ('' disables); weight chosen on the tune split
    lexical_model: str = field(default_factory=lambda: os.getenv("VTGRANTS_LEXICAL_MODEL", "lsa-256"))
    lexical_weight: float = field(default_factory=lambda: float(os.getenv("VTGRANTS_LEXICAL_WEIGHT", "0.3")))
    data_dir: Path = field(default_factory=lambda: _path("VTGRANTS_DATA_DIR", PROJECT_ROOT / "data"))
    input_dir: Path = field(default_factory=lambda: _path("VTGRANTS_INPUT_DIR", PROJECT_ROOT))
    # Offline mode: serve only from the HTTP cache, never touch the network (used by tests/CI).
    offline: bool = field(default_factory=lambda: os.getenv("VTGRANTS_OFFLINE", "0") == "1")
    # Reference "today"; overridable so backtests and fixtures are reproducible.
    today: date = field(default_factory=lambda: date.fromisoformat(os.getenv("VTGRANTS_TODAY", date.today().isoformat())))

    @property
    def db_path(self) -> Path:
        return _path("VTGRANTS_DB", self.data_dir / "vtgrants.sqlite")

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "http_cache"

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "vectors"

    @property
    def user_agent(self) -> str:
        contact = self.contact_email or "unset-contact"
        return f"vtgrants/0.1 (VT research-office faculty/grant matching; mailto:{contact})"


def get_settings() -> Settings:
    return Settings()
