# Install Robotic Arm Control

Extract the release ZIP to a writable folder and keep the `install` directory with the rest of the release. The first installation needs internet access to download Python packages.

## Windows desktop client

1. Install Python 3.11 or 3.12. If setup reports that it must compile PyBullet, install Visual Studio C++ Build Tools and retry.
2. Double-click `install-windows.bat`. It installs the client dependencies for this copy and adds the **Robotic Arm Control** shortcut to your Windows desktop.
3. Double-click the desktop shortcut to open the client.

To uninstall, close the client and double-click `uninstall-windows.bat`. It removes this copy's Python environment and desktop shortcut. The extracted files, settings, and recordings remain available. You can delete the extracted folder separately.

## Ubuntu robot server

The server requires Python 3.11 or newer with venv support. On Ubuntu 24.04, run `sudo apt install python3 python3-venv` if needed. For I²C hardware setup, see the [server guide](../README_SERVER.md).

From the extracted release directory, run:

```sh
sh install/install-ubuntu.sh
```

Set `ARM_TOKEN` in your shell as described in the server guide, then start the server:

```sh
sh install/run-ubuntu.sh
```

To uninstall, stop the server and run `sh install/uninstall-ubuntu.sh`. It removes this copy's server environment and leaves system packages, the extracted files, and settings in place.
