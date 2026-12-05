# Night Guard config scripts

This is the authoritative guide to scripts in `config/`. Other project documents should link here instead of repeating script behavior.

Run commands from the project root. Scripts locate project files relative to their own location. Ubuntu scripts use Bash. Use the Windows `.bat` entrypoints from Command Prompt; they call the PowerShell implementation where Windows-specific firewall and shortcut management is needed.

## Ubuntu server

Install or repair the Ubuntu server setup:

```bash
bash config/install-ubuntu.sh
```

This installs the server's system and Python dependencies, creates `python/server.env` only if it is missing, configures the UFW rule for `SERVER_PORT`, writes `night_guard_camera_server.service` under `/etc/systemd/system`, enables it at boot, and starts it. The service runs the server as the account that invokes installation and has the `video` supplementary group. Set `NIGHT_GUARD_LAN_CIDR` to limit inbound UFW access, for example:

```bash
NIGHT_GUARD_LAN_CIDR=192.168.1.0/24 bash config/install-ubuntu.sh
```

Run or restart the server service:

```bash
bash config/run-camera-server-ubuntu.sh
```

The launcher checks whether `night_guard_camera_server.service` is registered. If it is missing, the launcher runs the installer to create and enable it. Then the launcher enables and restarts the service. Use the same Ubuntu account used to install the service.

Update the server's Python dependencies and refresh/restart the service if installed:

```bash
bash config/update-ubuntu.sh
```

Remove the Ubuntu server service and its Night Guard firewall rule:

```bash
bash config/uninstall-ubuntu.sh
```

Uninstall preserves project files, `server.env`, and shared OS/Python packages. For service logs and manual stop/restart controls, use `journalctl -u night_guard_camera_server.service`, `systemctl stop night_guard_camera_server.service`, or `systemctl restart night_guard_camera_server.service`.

The lower-level `init-camera-server-ubuntu.sh` and `uninit-camera-server-ubuntu.sh` remain available for dependency/firewall setup and teardown without using the new install entry points. The run launcher invokes `install-ubuntu.sh` when it discovers no registered service.

## Other platform setup and launch

The existing role-specific setup and launch scripts are:

| Platform and role | Setup | Launch |
|---|---|---|
| Ubuntu desktop client | `bash config/init-client-ubuntu.sh` | `bash config/run-client-ubuntu.sh` |
| Windows server | `config\init-camera-server-windows.bat` | `config\run-camera-server-windows.bat` |
| Windows desktop client | `config\install-client-windows.bat` | Desktop shortcut or `config\run-client-windows.bat` |

To remove setup, use `config\uninit-camera-server-windows.bat` or `config\uninit-client-windows.bat`. Windows setup needs an elevated Command Prompt to add firewall rules. Server setup allows inbound TCP on the configured `SERVER_PORT`; the client setup configures outbound access for its configured server URL. The control port is reserved and is not opened.

The Windows client installer prompts for a drive letter and installs into `X:\NightGuard` on that drive. It preserves a destination `python\client.env` if one already exists. Setup creates a **Night Guard Client** shortcut on the current user's desktop that launches the installed copy. Server setup does not create a desktop shortcut. Client unsetup removes the shortcut.

## Configuration and dependency files

Server settings live in `python/server.env`; client settings live in `python/client.env`. Setup preserves an existing environment file. Review and configure the relevant file before starting the app. Server dependencies are recorded in root-level `requirements-server.txt`; client dependencies are recorded in root-level `requirements-client.txt`.

## Related scripts

- `stop-camera-server-ubuntu.sh` stops the registered service and any server process launched directly from this checkout.
- `restart-camera-server-ubuntu.sh` stops the service and direct process, then invokes the normal run launcher.
- `debug-camera-server-ubuntu.sh` runs interactive server diagnostics.
- `verify_apps.py` checks application behavior with simulated cameras and an offscreen GUI; it does not validate real camera hardware.
