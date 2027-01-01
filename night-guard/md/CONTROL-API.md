# Night Guard motion API

See [installation and hardware setup](README-control-server.md) first. The default base URL is http://127.0.0.1:14098 on the robot. The camera service on 14095 does not accept motion commands.

## Connect from Windows

TCP 14098 carries client commands for propulsion, steering and camera movement. TCP 14095 carries video and camera status. The two services do not exchange messages. If internal communication becomes necessary, use a separate local socket or a dedicated loopback port outside the client firewall list.

Keep the loopback default and open an SSH tunnel. Replace ROBOT_USER with the Ubuntu account and adjust the robot IP if it changes.

```powershell
ssh -N -L 14098:127.0.0.1:14098 ROBOT_USER@192.168.12.56
```

Leave that session open. Use curl.exe in a second terminal. Loopback trusts local processes unless a token is configured. For a non-loopback CONTROL_HOST the server requires a random NIGHT_GUARD_CONTROL_TOKEN of at least 32 characters. Store it in /etc/night-guard-control.env with root-only permissions, restart control and send the Authorization header with Bearer followed by the token on every request. HTTP is unencrypted. Restrict network access to a trusted encrypted network and authorized clients. Never expose the control port publicly.

## Commands

POST requests take no body. Each row lists alternative paths. Use one motion client at a time. Commands from multiple clients can override each other.

| Method | Path | Effect |
| --- | --- | --- |
| GET | /status | Return mode, signed speed percentage and commanded servo positions |
| POST | /drive/forward or /drive/backward | Apply the configured speed and renew the drive timeout |
| POST | /stop or /drive/stop | Set both drive outputs to zero |
| POST | /steer/left, /steer/right or /steer/center | Set steering without starting propulsion |
| POST | /camera/front/left or /camera/front/right | Step pan |
| POST | /camera/front/up or /camera/front/down | Step tilt |
| POST | /camera/front/center | Center both axes |

Replace front with back, left or right for other configured cameras. Position values range from -100 to 100 percent of calibrated travel. Null means no position has been requested. Status reflects commands, not sensor feedback.

While the user holds a drive button, send a new drive request every 100 ms with the default 400 ms timeout. Keep only one request in flight. On release, focus loss or stale video, stop renewing and send /stop. Never retry old drive commands after reconnecting. Stop and wait for the wheels to halt before reversing. A direct reversal stops propulsion and returns HTTP 400.

## Simulation check

Check that the first response reports simulation before continuing.

```powershell
curl.exe http://127.0.0.1:14098/status
curl.exe -X POST http://127.0.0.1:14098/steer/left
curl.exe -X POST http://127.0.0.1:14098/drive/forward
curl.exe -X POST http://127.0.0.1:14098/stop
curl.exe -X POST http://127.0.0.1:14098/steer/center
curl.exe -X POST http://127.0.0.1:14098/camera/front/up
curl.exe -X POST http://127.0.0.1:14098/camera/front/center
```

Successful commands return HTTP 200 and JSON status. Invalid commands return 400. Invalid credentials and browser Origin requests return 403. Unknown GET endpoints return 404. On hardware errors the server attempts to stop drive output and return 503. Treat any missing or failed response as a reason to stop sending motion commands.
