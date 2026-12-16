# SQLite clinic receptionist

The project contains two standalone Python versions. Run one at a time on port 5000.

| File | Behavior |
|---|---|
| `speech_therapist_sqlite_server.py` | The previously optimized traditional version. Uses keypad choices and recognized phrases. |
| `chat-speech_therapist_sqlite_server.py` | Uses local Qwen when the first spoken request does not match a menu phrase. Keypad choices and later appointment steps use the existing Python flow. Billing requests direct the caller to the front desk. |

Both versions use the same appointment database path by default. Set a separate
`SCHEDULE_DB` in a test directory for a clean schedule. Use fake data during testing.

## Setup on Windows or Ubuntu

See the [setup guide](../config/README.md) for ngrok and Twilio webhooks.

From the project root on Windows:

```powershell
.\config\init.bat
```

From the project root on Ubuntu:

```bash
bash config/init.sh
```

Both scripts install the Python dependencies for the current user, install
Ollama if needed, and download `qwen3:1.7b` if it is missing. They use the
installed Python directly. The Windows script uses WinGet for missing software.
Ubuntu may prompt for `sudo` to install system packages.

Supply your Twilio settings through environment variables or `config/.env-credentials`.
The Python servers and launcher also read `python/.env` and the root `.env`
as fallbacks, in that order. Set `QWEN_MODEL` there to select a different Ollama model. Keep
`doctors_map.json` and any staff-approved forwarding numbers in the `python`
directory. The launcher creates an empty `admin_numbers.txt` when the file is
missing.

To open the configured Qwen model in the terminal, run
`.\config\run-ollama.bat` on Windows or `bash config/run-ollama.sh` on Ubuntu.

To stop a terminal Qwen session from another terminal, run
`.\config\stop_ollama.bat` on Windows or `bash config/stop_ollama.sh` on Ubuntu.
Run `.\config\uninit.bat` or `bash config/uninit.sh` to stop the project's sessions.

## Start and stop the server

On Windows, run `.\config\run-server.bat` to launch the chat server in the
foreground. Use Ctrl+C or run `.\config\stop_server.bat` from another terminal
to stop it.

On Ubuntu, run `bash config/run-server.sh` as the account that owns the project.
It registers `speech-therapist.service` with systemd when needed, starts it,
and enables it at boot. The command may ask for `sudo` to configure systemd.
Put settings needed at boot in `config/.env-common`.
Use `bash config/stop_server.sh` to stop the server and disable startup at boot.
View the service logs with `journalctl -u speech-therapist.service`.

To run a server directly, start Ollama, change to the `python` directory,
and run `python chat-speech_therapist_sqlite_server.py` on Windows or use
`python3` on Ubuntu. Use `speech_therapist_sqlite_server.py` for the traditional
version. Run one server at a time.

Configure the Twilio test number's incoming-call webhook to POST to the
public HTTPS URL ending in `/voice`. The tunnel forwards traffic to port 5000.

## What Qwen receives

For a phrase such as “I can’t make Tuesday. Can we move it?”, Python sends the
speech transcript, the classification instructions, and a JSON schema to
local Ollama. An example response is `{"action":"reschedule"}`. Python enters
its existing rescheduling workflow and asks for the details it needs.
If Ollama is unavailable or cannot classify the request, the app repeats
the spoken and keypad menu.

The chat version uses Qwen for intent only. It collects the provider, day,
and time through the existing prompts.

## Test scope

The ZIP is for testing with fake patient data. This package does not add
Twilio signature verification. The traditional version retains its existing
card-data collection and logging. The chat version skips card collection and
directs billing callers to the front desk. Live Twilio calls and model latency
on the Pi need to be tested on your equipment.

## How to read the JSON schema

In the schema below, `type`, `properties`, `enum`, and `required` are standard
JSON Schema keywords. The key `action` appears under `properties` because the
app defines it as a field. The string `"action"` inside the `required` array
refers back to that field.

```json
{
  "type": "object",
  "properties": {
    "action": { "enum": ["book", "cancel", "reschedule", "billing_handoff", "voicemail", "clarify"] }
  },
  "required": ["action"]
}
```

An example model response is `{"action":"book"}`.

Open `receptionist_flow.mmd` in a Mermaid viewer to see both server paths.

## Server files in Markdown

- [Qwen receptionist server](chat-speech_therapist_sqlite_server.md)
- [Traditional receptionist server](speech_therapist_sqlite_server.md)
