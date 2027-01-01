# Night Guard

- [Camera server guide](README-server.md) covers USB camera setup, capture resolution, HTTP streams, and camera status.
- [Control server guide](README-control-server.md) covers motor and servo setup. The [control API](CONTROL-API.md) describes movement commands and authentication.
- [Desktop client guide](README-client.md) covers connecting to the server, the four-camera display, and zoom controls.
- [Config scripts README](../config/README.md) is the authoritative description of setup, launch, update, and removal scripts.
- [Implementation specification](AGENTS.md) describes project requirements.

## Communication ports

| TCP port | Connection | Purpose and current status |
| --- | --- | --- |
| 14095 | Desktop client ↔ camera server | Live video and camera status are available. |
| 14098 | Desktop client ↔ control server | The API supports driving, steering and camera pan and tilt. The desktop client does not yet send these commands. |
| 14099 | Camera server ↔ control server | Proposed for autonomous navigation. Neither server currently opens this port. |

The [firewall configuration](../python/.env.firewall) lists 14095 and 14098. The control server defaults to simulation mode and listens on 127.0.0.1. Direct remote control requires a reachable listening address and authentication.

## Planned autonomous navigation

The camera server could send target coordinates (X, Y, Z), distance, direction, detected obstacles and object tracking updates to the control server. The control server would use those observations to decide whether and how to move the robot. **A manual stop must always override autonomous movement.**

While both servers run on the same Raspberry Pi, the proposed internal connection should listen only on `127.0.0.1:14099`. Keep 14099 out of `.env.firewall` so the navigation interface stays local.
