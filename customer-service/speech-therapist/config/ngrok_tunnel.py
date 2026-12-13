"""Install or start the ngrok agent for the receptionist."""

from getpass import getpass
from http.client import HTTPConnection, HTTPSConnection, HTTPException
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from dotenv import dotenv_values


CONFIG = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"
ORIGIN = "http://127.0.0.1:5000"


def tunnel_settings():
    settings = dotenv_values(CONFIG / ".env-common", encoding="utf-8-sig")
    if "TUNNEL_PROVIDER" not in settings:
        settings = dotenv_values(CONFIG / ".env-config", encoding="utf-8-sig")
    return settings if settings.get("TUNNEL_PROVIDER") == "ngrok" else None


def find_ngrok():
    binary = shutil.which("ngrok")
    if not binary and WINDOWS and os.getenv("LOCALAPPDATA"):
        directory = Path(os.environ["LOCALAPPDATA"]) / "Microsoft" / "WindowsApps"
        binary = shutil.which("ngrok", path=str(directory))
    return binary


def install_windows_ngrok():
    if find_ngrok():
        return
    if not shutil.which("winget"):
        raise RuntimeError("Install ngrok from the Microsoft Store or enable WinGet.")
    subprocess.run(
        ["winget", "install", "--name", "ngrok", "--exact", "--source", "msstore",
         "--accept-package-agreements", "--accept-source-agreements"],
        check=True,
    )


def voice_reachable(hostname=None):
    connection = HTTPSConnection(hostname, timeout=4) if hostname else HTTPConnection("127.0.0.1", 5000, timeout=4)
    try:
        connection.request("GET", "/voice")
        response = connection.getresponse()
        return response.status == 405 and "POST" in response.getheader("Allow", "")
    except (OSError, HTTPException):
        return False
    finally:
        connection.close()


def wait_for_voice(hostname=None, *, timeout=45):
    deadline = time.monotonic() + timeout
    while not voice_reachable(hostname):
        if time.monotonic() >= deadline:
            return False
        time.sleep(2)
    return True


def ensure_ngrok(settings):
    hostname = settings.get("NGROK_HOSTNAME") or ""
    if not re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", hostname):
        raise RuntimeError("Set NGROK_HOSTNAME to the assigned hostname.")
    if not wait_for_voice(timeout=120):
        raise RuntimeError("The local server did not respond on port 5000. Check its logs and rerun.")
    if voice_reachable(hostname):
        return

    binary = find_ngrok()
    if not binary:
        raise RuntimeError("Run the platform's init script before starting ngrok.")
    token = (os.getenv("NGROK_AUTHTOKEN") or settings.get("NGROK_AUTHTOKEN")
             or getpass("NGROK_AUTHTOKEN (hidden): ")).strip()
    if not token or any(character.isspace() for character in token):
        raise RuntimeError("Enter a valid NGROK_AUTHTOKEN.")
    environment = {
        key: value for key, value in os.environ.items()
        if key not in {"CLOUDFLARE_API_TOKEN", "GODADDY_PAT", "TWILIO_AUTH_TOKEN"}
    }
    environment["NGROK_AUTHTOKEN"] = token
    process = subprocess.Popen(
        [binary, "http", ORIGIN, "--url", f"https://{hostname}"],
        cwd=CONFIG.parent, env=environment, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        **({"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {"start_new_session": True}),
    )
    try:
        if not wait_for_voice(hostname):
            raise RuntimeError(
                f"https://{hostname}/voice is not ready. Verify the ngrok authtoken and assigned hostname."
            )
    except BaseException:
        if process.poll() is None:
            process.terminate()
            process.wait()
        raise
    return process


if __name__ == "__main__":
    try:
        settings = tunnel_settings()
        if settings is not None:
            ensure_ngrok(settings)
    except (EOFError, OSError, RuntimeError) as error:
        raise SystemExit(f"ngrok startup failed: {error}")
