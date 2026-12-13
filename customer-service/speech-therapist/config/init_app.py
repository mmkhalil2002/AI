"""Install project dependencies and launch the chat receptionist."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


CONFIG = Path(__file__).resolve().parent
ROOT = CONFIG.parent
APP_DIR = ROOT / "python"
REQUIREMENTS = (
    "dateparser", "Flask", "openai", "python-dateutil", "python-dotenv",
    "pytz", "twilio", "tzdata",
)
OLLAMA_ADDRESS = "127.0.0.1:11434"
OLLAMA_ENV = {**os.environ, "OLLAMA_HOST": OLLAMA_ADDRESS}
LOCAL_HTTP = build_opener(ProxyHandler({}))
SESSION_DIR = ROOT / ".runtime" / sys.platform
LEGACY_SESSION_DIR = ROOT / (".venv-windows" if os.name == "nt" else ".venv-ubuntu") / "speech-therapist-sessions"


def install_dependencies(stop_file):
    requirements = ROOT / "requirements.txt"
    try:
        with requirements.open("x", encoding="utf-8") as file:
            file.write("\n".join(REQUIREMENTS) + "\n")
    except FileExistsError:
        pass
    command = [sys.executable, "-m", "pip", "install", "--user"]
    if os.name != "nt" and (Path(sysconfig.get_path("stdlib")) / "EXTERNALLY-MANAGED").exists():
        command.append("--break-system-packages")
    return run_foreground([*command, "-r", str(requirements)], stop_file)


def find_ollama(*, provision):
    executable = shutil.which("ollama")
    if executable:
        return executable
    if os.name == "nt":
        installed = Path(os.environ["LOCALAPPDATA"]) / "Programs/Ollama/ollama.exe"
        if provision and not installed.is_file():
            winget = shutil.which("winget")
            if not winget:
                raise RuntimeError("Install Ollama or enable WinGet to install it automatically.")
            subprocess.run(
                [winget, "install", "--id", "Ollama.Ollama", "--exact",
                 "--source", "winget", "--accept-source-agreements",
                 "--accept-package-agreements"],
                check=True,
            )
        if installed.is_file():
            return str(installed)
    else:
        for directory in (Path("/usr/local/bin"), Path("/usr/bin")):
            installed = directory / "ollama"
            if installed.is_file():
                return str(installed)
    raise RuntimeError("Ollama is missing from PATH and the default install location.")


def ollama_ready():
    try:
        with LOCAL_HTTP.open(f"http://{OLLAMA_ADDRESS}/api/version", timeout=1):
            return True
    except (URLError, TimeoutError):
        return False


def run_foreground(command, stop_file, *, start_tunnel=None, **kwargs):
    if stop_file is None and start_tunnel is None:
        return subprocess.call(command, **kwargs)
    process = subprocess.Popen(command, **kwargs)
    tunnel = None
    try:
        if start_tunnel is not None:
            tunnel = start_tunnel()
        while True:
            try:
                return process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                if stop_file is not None and stop_file.exists():
                    return 0
    finally:
        if tunnel is not None:
            stop_process(tunnel)
        stop_process(process)


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def stop_sessions(pattern):
    sessions = [session for directory in (SESSION_DIR, LEGACY_SESSION_DIR) for session in directory.glob(pattern)]
    for session in sessions:
        try:
            (session / "stop").touch()
        except FileNotFoundError:
            pass
    deadline = time.monotonic() + 15
    while any(session.exists() for session in sessions):
        if time.monotonic() >= deadline:
            raise RuntimeError("A session did not exit. Close its terminal with Ctrl+C and retry.")
        time.sleep(0.25)


def run_app(ollama_only, stop_file, *, prepare_only=False, provision=True, with_tunnel=False):
    if provision:
        result = install_dependencies(stop_file)
        if result or stop_file.exists():
            return result

    start_tunnel = None
    if os.name == "nt" and (prepare_only or with_tunnel):
        from ngrok_tunnel import ensure_ngrok, install_windows_ngrok, tunnel_settings

        settings = tunnel_settings()
        if settings is not None:
            if prepare_only:
                install_windows_ngrok()
            if with_tunnel:
                start_tunnel = lambda: ensure_ngrok(settings)
    sys.path.insert(0, str(APP_DIR))
    from receptionist_config import load_environment

    load_environment()
    model = os.environ.get("QWEN_MODEL", "qwen3:1.7b")
    executable = find_ollama(provision=provision)
    service = None
    try:
        if not ollama_ready():
            service = subprocess.Popen(
                [executable, "serve"], env=OLLAMA_ENV,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            deadline = time.monotonic() + 30
            while not ollama_ready():
                if service.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"Ollama failed to start at {OLLAMA_ADDRESS}.")
                time.sleep(0.5)

        if provision:
            show = subprocess.run(
                [executable, "show", model], env=OLLAMA_ENV,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            if show.returncode:
                result = run_foreground([executable, "pull", model], stop_file, env=OLLAMA_ENV)
                if result or stop_file.exists():
                    return result
        if ollama_only:
            return run_foreground([executable, "run", model], stop_file, env=OLLAMA_ENV)
        (APP_DIR / "admin_numbers.txt").touch(exist_ok=True)
        if prepare_only:
            return 0
        return run_foreground(
            [sys.executable, "-B", "chat-speech_therapist_sqlite_server.py"],
            stop_file,
            cwd=APP_DIR,
            start_tunnel=start_tunnel,
        )
    finally:
        if service is not None:
            stop_process(service)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ollama-only", action="store_true", help="open Qwen in the terminal")
    mode.add_argument("--prepare-server", action="store_true", help="provision server dependencies")
    mode.add_argument("--serve", action="store_true", help="start the provisioned systemd server")
    mode.add_argument("--run-prepared", action="store_true", help="start a prepared foreground server")
    mode.add_argument("--run-server", action="store_true", help="start the prepared server and configured tunnel")
    mode.add_argument("--stop-ollama", action="store_true", help="stop project Qwen sessions")
    mode.add_argument("--stop-server", action="store_true", help="stop foreground server sessions")
    mode.add_argument("--stop-all", action="store_true", help="stop all project sessions")
    options = parser.parse_args()
    try:
        if options.stop_all:
            stop_sessions("*")
        elif options.stop_ollama:
            stop_sessions("ollama-*")
        elif options.stop_server:
            stop_sessions("app-*")
        elif options.serve:
            sys.exit(run_app(False, None, provision=False))
        else:
            SESSION_DIR.mkdir(parents=True, exist_ok=True)
            prefix = "ollama-" if options.ollama_only else "app-"
            with TemporaryDirectory(prefix=prefix, dir=SESSION_DIR) as session:
                sys.exit(run_app(
                    options.ollama_only, Path(session) / "stop",
                    prepare_only=options.prepare_server,
                    provision=not (options.run_prepared or options.run_server),
                    with_tunnel=options.run_server,
                ))
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Setup failed: {error}")
