# Night Guard config scripts

This is the authoritative guide to scripts in `config/`. Other project documents should link here instead of repeating script behavior.

Run commands from the project root. Scripts locate project files relative to their own location. Ubuntu scripts use Bash. Use the Windows `.bat` entrypoints from Command Prompt; they call the PowerShell implementation where Windows-specific firewall and shortcut management is needed.

## Firewall ports

Edit [python/.env.firewall](../python/.env.firewall) on each machine. The default is `TCP_PORTS=14095,14098` for video and client motion commands respectively. Use `TCP_PORTS=` to remove all rules managed for that role. Invalid ports abort firewall changes.

Run the relevant launcher with `-install` or `-update` to apply changes. On Windows use an elevated terminal and edit the installed client's copy before updating. Server rules allow inbound traffic and client rules allow outbound traffic. Uninstall removes that role's rules even if the settings file is missing. Ubuntu leaves an inactive UFW inactive.

Firewall permissions do not change the listening address. Control defaults to loopback. For direct access over a trusted encrypted network, follow the [control guide](../md/CONTROL-API.md) to configure the robot's interface and authentication. Restrict inbound access to the client. Neither server currently needs an internal network port.

## Ubuntu server management

Run one command from the project root as the robot user. [server-ubuntu.sh](server-ubuntu.sh) manages the camera and control services together.

| Command | Effect |
| --- | --- |
| `bash config/server-ubuntu.sh -install` | Install dependencies, enable both services at boot and start them |
| `bash config/server-ubuntu.sh -start` | Start both services, installing them if needed. |
| `bash config/server-ubuntu.sh -restart` | Restart both installed services and reread both settings files |
| `bash config/server-ubuntu.sh -stop` | Stop both services and manually launched server processes from this checkout |
| `bash config/server-ubuntu.sh -status` | Show both systemd units |
| `bash config/server-ubuntu.sh -update` | Upgrade dependencies, reinstall both units and restart them |
| `bash config/server-ubuntu.sh -uninstall` | Remove both units and the server firewall rules. Keep settings and packages |
| `bash config/server-ubuntu.sh -debug` | Open the interactive camera diagnostic menu |

Set NIGHT_GUARD_LAN_CIDR before installation to limit the server firewall rules, for example `NIGHT_GUARD_LAN_CIDR=192.168.12.0/24 bash config/server-ubuntu.sh -install`. Control defaults to loopback in simulation mode. See the [control guide](../md/README-control-server.md) and [motion API](../md/CONTROL-API.md).

## Windows server management

Run `config\server-windows.bat` from Command Prompt or `bash config/server-ubuntu.sh` on Ubuntu with no arguments to display help. Both accept `-help`, `-install`, `-start`, `-stop`, `-restart`, `-status`, `-debug`, `-update` and `-uninstall`. Plain commands without a dash still work.

Windows runs both programs as background processes in the current user session. Use `-install` once before `-start`. Windows requires simulation mode for control. Use `-debug` to inspect process states and recent logs under `%LOCALAPPDATA%\NightGuard\logs`. Uninstall stops both processes and removes the server firewall rules while keeping Python packages and configuration.

## Desktop client

Run `config\client-windows.bat` or `bash config/client-ubuntu.sh` without arguments to see help. Both accept `-help`, `-install`, `-start`, `-stop`, `-restart`, `-status`, `-debug`, `-update` and `-uninstall`.

Run client commands from the same project copy you want to manage. On Windows, after installation use the launcher in the selected drive's NightGuard folder. The desktop shortcut opens that copy. Existing shortcuts pointing to the old launcher can be refreshed with `-update` from the installed folder once it contains the new scripts. On Ubuntu, launch from a graphical desktop session. Update refreshes dependencies and setup. Restart reloads client.env. Uninstall leaves application files and settings in place.

## Platform setup and launch

The existing role-specific setup and launch scripts are:

| Platform and role | Setup | Launch |
|---|---|---|
| Ubuntu desktop client | `bash config/client-ubuntu.sh -install` | `bash config/client-ubuntu.sh -start` |
| Windows server | `config\server-windows.bat -install` | `config\server-windows.bat -start` |
| Windows desktop client | `config\client-windows.bat -install` | Desktop shortcut or `config\client-windows.bat -start` |

To remove setup, use `config\server-windows.bat -uninstall` or `config\client-windows.bat -uninstall`. Windows firewall changes require an elevated Command Prompt. Both roles use the TCP port list in `python/.env.firewall`.

The Windows client installer prompts for a drive letter and installs into `X:\NightGuard` on that drive. It preserves a destination `python\client.env` if one already exists. Setup creates a **Night Guard Client** shortcut on the current user's desktop that launches the installed copy. Server setup does not create a desktop shortcut. Client unsetup removes the shortcut.

## Configuration and dependency files

Server settings live in `python/.env.camera` and `python/.env.control`; client settings live in `python/client.env`. Setup preserves an existing environment file. Review and configure the relevant file before starting the app. Server dependencies are recorded in root-level `requirements-server.txt`; client dependencies are recorded in root-level `requirements-client.txt`.

## Related scripts

- `verify_apps.py` checks application behavior with simulated cameras and an offscreen GUI; it does not validate real camera hardware.
