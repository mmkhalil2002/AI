# Install, update, run, and uninstall

The platform install scripts call the matching `init-*` script to create or refresh a dedicated Python environment. They install runtime dependencies only; they do not remove system packages or install development tools. Configure the application in [`config/.env-common`](../config/.env-common). The script list and configuration guidance are in [`config/README.md`](../config/README.md).

## Windows client

Install or refresh the client environment and create the desktop shortcut:

```bat
config\install-windows.bat
```

`install-windows.bat` calls `init-client-windows.bat`, which creates or updates the client virtual environment and installs `requirements-client.txt`. To initialize that environment without creating the shortcut, run `config\init-client-windows.bat` directly.

Start the client with the desktop shortcut or:

```bat
config\run-client-windows.bat
```

The run script starts the client and initializes the environment if it is missing. Set `ARM_TOKEN` in the Windows process environment before connecting to the server; use the same secret configured for the Ubuntu service. Keep the token out of `.env-common`. To fetch a fast-forward update from the configured Git remote, refresh dependencies, and recreate the shortcut, run:

```bat
config\update-windows.bat
```

Git is required for updates. Close the client before running the update script. It stops if tracked local changes are present or the checkout cannot fast-forward; commit or stash tracked changes before updating. When ready to remove the client, uninstall with:

```bat
config\uninstall-windows.bat
```

Uninstall removes the client virtual environment and this application's desktop shortcut. It leaves the project checkout and other Python installations in place.

## Ubuntu server

Install the Ubuntu prerequisites if needed, then install the server environment and systemd service:

```sh
sudo apt update
sudo apt install python3 python3-venv i2c-tools
sh config/install-ubuntu.sh
```

Run the installer as your normal Linux user, without `sudo`; it uses `sudo` only to register the service. `install-ubuntu.sh` calls `init-server-ubuntu.sh` to create or refresh the server virtual environment and install `requirements-server.txt`. It then installs `robot-arm-server.service` for the current user and enables it at boot when the server secret is configured.

System services do not inherit `ARM_TOKEN` from a terminal. The installer creates a protected file at `~/.config/robot-arm/server.env`. If `ARM_TOKEN` is already exported when you install, it saves that token there if the file does not already exist. Otherwise, edit the file and add a shared secret of at least 16 characters:

```text
ARM_TOKEN=replace-with-a-shared-secret-of-at-least-16-characters
```

Use letters, numbers, underscores, and hyphens in this service token. Keep it private. Do not put it in `config/.env-common`. When using TLS, also add both certificate paths to the same protected file:

```text
ARM_TLS_CERT=/absolute/path/to/certificate.pem
ARM_TLS_KEY=/absolute/path/to/private-key.pem
```

Keep the private key readable only by the service user. After saving `server.env`, enable and start the service:

```sh
sudo systemctl enable --now robot-arm-server.service
```

Useful service commands:

```sh
sudo systemctl status robot-arm-server.service
sudo systemctl restart robot-arm-server.service
sudo systemctl stop robot-arm-server.service
sudo journalctl -u robot-arm-server.service -f
```

The service runs as the user who installed it. The unit includes the `i2c` and `video` supplementary groups when those groups exist. Check that the user and service can access the PCA9685 and camera devices before selecting hardware mode.

Start or check the server service with:

```sh
sh config/run-server-ubuntu.sh
```

Stop it through the same script with:

```sh
sh config/run-server-ubuntu.sh stop
```

The run script checks whether `robot-arm-server.service` is installed. If it is missing, the script calls `install-ubuntu.sh` to create the runtime environment and register the service. It then checks the protected `server.env` token and enables and starts the service with `systemctl` if it is not already running. Run it as the normal Linux user, without `sudo`; it requests `sudo` only for service management. If the service secret is missing or invalid, add a valid `ARM_TOKEN` to `~/.config/robot-arm/server.env` and run the command again.

For a one-time foreground run instead of the systemd service, stop the service first, then use:

```sh
sh config/run-server-ubuntu.sh --foreground
```

Foreground mode initializes the environment if needed and refuses to start while the system service is active. Supply `ARM_TOKEN` in the foreground process environment. Do not run a second server process on the same port.

To fetch a fast-forward update, refresh runtime dependencies, and restart the service when it is enabled and configured, run:

```sh
sh config/update-ubuntu.sh
```

Git is required for updates. The update script stops if tracked local changes are present or the checkout cannot fast-forward. Commit or stash tracked changes before updating. It uses the configured Git remote and does not install or remove system packages.

Uninstall the service and its dedicated Python environment with:

```sh
sh config/uninstall-ubuntu.sh
```

The uninstaller disables and removes `robot-arm-server.service`, then removes only the server virtual environment. It keeps the project checkout, system packages, and protected `~/.config/robot-arm/server.env` file. Delete that secret file manually only if you no longer need the server token.

## Environment locations

By default, the Windows client environment is under `%LOCALAPPDATA%\robot-arm\client-env-py311` or `client-env-py312`. Ubuntu stores the server environment under `${XDG_DATA_HOME:-$HOME/.local/share}/robot-arm/server-env`. Set `ARM_CLIENT_ENV` or `ARM_SERVER_ENV` before install, update, run, or uninstall to use a different location. Set `ARM_PYTHON` to select a Python executable. The client supports Python 3.11 or 3.12; the Ubuntu server requires Python 3.11 or newer.
