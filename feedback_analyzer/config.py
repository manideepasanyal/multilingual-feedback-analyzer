"""Central place for reading configuration from the environment.

Values come from real environment variables (as in Docker or the cloud) or,
during local development, from a git-ignored .env file.
"""

import os

from dotenv import load_dotenv

# Load .env once at import time. Variables that are already set in the
# environment win (override=False), so Docker/cloud settings take priority.
load_dotenv(override=False)


class MissingConfigError(RuntimeError):
    """Raised when a required setting is not configured."""


def get_anthropic_api_key() -> str:
    """Return the Anthropic API key, or fail with a clear message."""
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise MissingConfigError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return key


def get_database_url() -> str:
    """Return the PostgreSQL connection URL, or fail with a clear message."""
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise MissingConfigError(
            "DATABASE_URL is not set. See .env.example and start the database with "
            "'docker compose up -d db'."
        )
    return url
