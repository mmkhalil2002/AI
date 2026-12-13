"""Shared environment loading for the receptionist servers and launcher."""

from pathlib import Path

from dotenv import load_dotenv


APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent


def load_environment():
    for path in (ROOT / "config" / ".env-common", APP_DIR / ".env", ROOT / ".env"):
        load_dotenv(path, override=False)
