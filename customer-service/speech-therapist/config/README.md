# Speech therapist receptionist setup

The chat server runs on Windows or Ubuntu and uses Ollama for local Qwen intent
classification. Twilio sends voice webhooks to your public HTTPS hostname.
ngrok forwards them to the server on port 5000.

Use a Twilio test number and fictitious patient data for this setup. The current
server lacks Twilio signature validation. Before routing real clinic calls,
add signature validation for each webhook using its public HTTPS URL and
review the deployment's handling of recordings, transcripts, and appointment
data. [Twilio webhook security](https://www.twilio.com/docs/usage/webhooks/webhooks-security)

## Requirements

Use the machine that will host the receptionist. You need Python 3.10 or newer,
an ngrok account, and a voice-capable Twilio
number for testing. If Python is missing, install it on Windows with
`winget install --id Python.Python.3.12 --exact`. On Ubuntu, run
`sudo apt-get update` followed by `sudo apt-get install python3 python3-venv`.
Run commands from the project root.

## Provider sign-in links

| Provider | Sign in | Where to go after signing in |
| --- | --- | --- |
| Twilio | [Twilio sign-in](https://www.twilio.com/login) | Open **Home → API keys and Auth tokens** for the Account Auth Token, or **Numbers & senders** for the test number and webhook configuration. |

## Use ngrok

Copy `.env-credentials.example` to `config/.env-credentials` for a new installation. The repository includes `config/.env-common` for shared clinic and model settings.
Set `TUNNEL_PROVIDER=ngrok` and fill in the assigned `NGROK_HOSTNAME`,
`NGROK_AUTHTOKEN`, and the app's Twilio settings. Keep credentials in the
Git-ignored `config/.env-credentials` file.

Run `.\config\init.bat` on Windows or `bash config/init.sh` on Raspberry Pi
OS or Ubuntu to install dependencies. Start the server with
`.\config\run-server.bat` on Windows or `bash config/run-server.sh` on Linux.
Startup reuses a reachable tunnel or starts ngrok after the local server is
ready. Keep the Windows terminal open while serving calls.

In Twilio, set the incoming call webhook to `https://<ngrok-hostname>/voice`
with **HTTP POST** after verifying the public route.

## Domain registration for future use

Keep the domain in `config/.env-credentials` registered with GoDaddy for future website or email
use. The current ngrok setup uses its assigned hostname and requires no domain
changes. [GoDaddy sign-in](https://sso.godaddy.com/)

## Local server and Twilio checks

### 1. Configure the local app

In Twilio Console, copy the Account SID, reveal the Auth Token, and copy the
test phone number in E.164 format. Use the account or subaccount that owns the
number. Put the Twilio settings below in `config/.env-credentials` and the clinic and model settings in `config/.env-common`.
[Find the Twilio Account SID and Auth Token](https://help.twilio.com/articles/55716118489243)

```dotenv
TWILIO_ACCOUNT_SID=AC_REPLACE_WITH_ACCOUNT_SID
TWILIO_AUTH_TOKEN=REPLACE_WITH_AUTH_TOKEN
TWILIO_NUMBER=+12025550123
TWILIO_VOICE_WEBHOOK_URL=https://your-host.ngrok-free.dev/voice
TWILIO_TTS_VOICE=Polly.Joanna-Neural
CLINIC_TZ=America/Chicago
CLINIC_NAME=EPIC Therapist
SESSION_DURATION=30
WORKING_HOURS_START=8
WORKING_HOURS_END=17
WORKING_DAYS=0,1,2,3,4
LUNCH_BREAK_START_H=12
LUNCH_BREAK_START_M=0
LUNCH_BREAK_END_H=13
LUNCH_BREAK_END_M=0
CLINIC_HOLIDAYS=New Year's Day,Memorial Day,Independence Day,Labor Day,Thanksgiving,Christmas
QWEN_MODEL=qwen3:1.7b
```

`SESSION_DURATION` sets the length in minutes for new appointments and
reschedules. Appointments must fit entirely within the opening and closing hours in
`CLINIC_TZ` and cannot overlap the lunch break. Working days are numbered from
Monday (0) through Sunday (6). Set both lunch times to the same value to
disable the break.
The listed U.S. holidays recur annually and include the observed weekday for
named holidays that fall on a weekend. Add an `MM-DD` date for an annual
closure or a `YYYY-MM-DD` date for a one-time closure. Leave
`CLINIC_HOLIDAYS` empty to disable holiday closures.

The app checks exported variables first, then `config/.env-credentials` and `config/.env-common`. It also supports `python/.env` and the root `.env` as fallbacks. Use files for settings needed by the Ubuntu boot
service. Keep credentials out of Git, and limit access to the file to the
account that runs the server.

- Review `python/doctors_map.json`. Keys identify providers and values are the
  names the receptionist speaks. Use fictional entries for testing.
- Add approved voicemail notification recipients to `python/admin_numbers.txt`,
  one E.164 number per line. An empty file leaves the recipient list empty. The
  launcher creates an empty file if needed.
- The default SQLite database is `python/appointment_data/appointments.sqlite3`.
  Use `SCHEDULE_DB` in `config/.env-common` to point tests at a separate database.
  See the [server notes](../python/README.md) for the two app variants.

### 2. Start the server and verify it locally

| Platform | Start | Stop | Restart |
| --- | --- | --- | --- |
| Windows | `.\config\run-server.bat` | `.\config\stop_server.bat` | `.\config\rerun-server.bat` |
| Ubuntu | `bash config/run-server.sh` | `bash config/stop_server.sh` | `bash config/rerun-server.sh` |

The Windows server runs in the terminal. Ubuntu installs and enables
`speech-therapist.service` at boot. Run the Ubuntu script as the project owner.
Both launchers append server standard error to `error/server-error.log`.
It can prompt for `sudo` for system packages and systemd. The setup installs
Python dependencies and Ollama as needed and downloads the configured model.
Run only one of the two server variants on port 5000.

Check that the local voice route responds. On Windows, use `curl.exe`.

```bash
curl -i http://127.0.0.1:5000/voice
```

Expect HTTP 405 for this GET request because the voice route accepts POST.
On Ubuntu, use `systemctl status speech-therapist.service` and
`journalctl -u speech-therapist.service -n 50` if the server fails to start.

### 3. Verify ngrok and configure Twilio

Set `TWILIO_VOICE_WEBHOOK_URL` in `config/.env-credentials` to the full public HTTPS
voice endpoint. For ngrok, use `https://<ngrok-hostname>/voice`. A GET to this
URL should return HTTP 405 and list POST in the Allow header.

In Twilio Console, open the number's incoming voice configuration. Set it to
**Webhook**, paste the URL from `TWILIO_VOICE_WEBHOOK_URL`, and select
**HTTP POST**. Save the change in Twilio.

If the number should also receive SMS in this app, set its incoming message
   webhook to `https://<ngrok-hostname>/sms` with **HTTP POST**. If a Messaging
   Service owns inbound routing, check that service's settings before changing
   the number. Outgoing appointment SMS requires a sender and account
   configured to send messages to your test destination.
4. Call the test number and confirm the greeting and keypad menu. Test spoken
   intent, appointments, and optional SMS or voicemail with fictitious data.
   The voicemail flow uses `/transcription` as a callback in its TwiML.
   Keep this path reachable on the same hostname.

[Twilio Voice webhooks](https://www.twilio.com/docs/usage/webhooks/voice-webhooks) ·
[Twilio incoming SMS configuration](https://help.twilio.com/articles/223136047-Configuring-Phone-Numbers-to-Receive-and-Respond-to-SMS-and-MMS-Messages)

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Local connection refused | Confirm the app is running and listening on port 5000. |
| Local route responds, public route fails | Check that ngrok is running with the hostname saved in `config/.env-credentials`. |
| Public route responds, but Twilio reports an error | Check the number's webhook URL and POST method, then inspect the call details and webhook errors in Twilio. |
| Keypad works, but Qwen doesn't classify speech | Confirm Ollama is reachable at `127.0.0.1:11434` and that `ollama list` includes the configured model. |
| Works in a shell, fails after Ubuntu reboot | Run `bash config/run-server.sh` to restart ngrok after reboot. |

