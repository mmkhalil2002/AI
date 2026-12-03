# Install and uninstall

Use Windows batch scripts and Ubuntu shell scripts in `config`. The Windows `.bat` files handle installation and removal, with small built-in PowerShell commands for shortcut and running-process checks.

## Requirements

- **Windows:** Python 3.11 or 3.12, internet access, and PowerShell. Installation adds the **Robotic Arm Control** desktop shortcut.
- **Ubuntu:** Python 3.11 or newer with `venv` support and internet access. On Ubuntu 24.04, install those prerequisites with `sudo apt install python3 python3-venv` if needed.

## Install

Windows (double-click or run from Command Prompt):

```bat
config\install-windows.bat
```

Ubuntu:

```sh
sh config/install-ubuntu.sh
```

The Windows client environment defaults to `%LOCALAPPDATA%/robot-arm/client-env-py311` or `client-env-py312`. The Ubuntu server environment defaults to `${XDG_DATA_HOME:-$HOME/.local/share}/robot-arm/server-env`. Set `ARM_CLIENT_ENV` or `ARM_SERVER_ENV` to select a different location. The installer installs only the runtime modules listed in the matching requirements file into the application's dedicated virtual environment. It does not uninstall packages from system Python or another environment, install development or test tools, upgrade pip, or install system packages. After installation, it checks that the required runtime modules import successfully.

To start the applications after installation, use `config/run-client-windows.bat` on Windows or `sh config/run-server-ubuntu.sh` on Ubuntu. The server requires `ARM_TOKEN` as described in [the server guide](../python/README_SERVER.md).

## Uninstall

Close the Windows client or stop the Ubuntu server, then run the matching native script to remove only the application's dedicated virtual environment:

```bat
config\uninstall-windows.bat
```

```sh
sh config/uninstall-ubuntu.sh
```

On Windows, the script also removes the desktop shortcut if it points to this application's client environment. On Ubuntu, it leaves system packages and project files in place. Set the same custom environment variable used during installation if you chose a non-default environment path.
