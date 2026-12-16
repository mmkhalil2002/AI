"""Shared environment loading for the receptionist servers and launcher."""

import os
from pathlib import Path

from dotenv import load_dotenv


APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent


def load_environment():
    for path in (ROOT / "config" / ".env-credentials", ROOT / "config" / ".env-common",
                 APP_DIR / ".env", ROOT / ".env"):
        load_dotenv(path, override=False, encoding="utf-8-sig")


def session_duration_minutes():
    setting = os.getenv("SESSION_DURATION") or os.getenv("APPOINTMENT_DURATION_MINUTES") or os.getenv("SESSION_TIME") or "30"
    try:
        minutes = int(setting)
    except ValueError as exc:
        raise ValueError("SESSION_DURATION must be a positive whole number of minutes.") from exc
    if minutes <= 0:
        raise ValueError("SESSION_DURATION must be a positive whole number of minutes.")
    return minutes
