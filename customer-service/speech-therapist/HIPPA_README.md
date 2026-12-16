# HIPAA safeguards for the speech therapy receptionist

## Run in commercial mode

Set `APP_MODE=commercial` and `COMMERCIAL_DATA_DIR` in the server environment or the private `config/.env-credentials` file. Use an existing absolute directory outside this repository on an encrypted volume with access limited to the service account and authorized staff. The server uses that directory for both `customers.json` and `appointments.sqlite3`. Existing records stay in their current location until the clinic migrates them.

Set `TWILIO_AUTH_TOKEN` and `TWILIO_VOICE_WEBHOOK_URL` in `config/.env-credentials`. The URL must be the public HTTPS URL Twilio uses, ending in `/voice` or `/voice/`, with no query string. Install updated dependencies using the project's init script, then start the server. Commercial mode uses Waitress on `127.0.0.1:5000`, so the HTTPS ingress or tunnel must forward to that local address.

Development mode is the default and uses the existing development setup. Use synthetic data and a test number when testing calls. Set commercial mode explicitly before routing real patient calls to this app.

## What the server enforces

- Commercial mode checks the Twilio signature on every voice POST before handling caller data. The check uses the configured public HTTPS origin and the received route, independent of forwarded host headers.
- Commercial mode suppresses detailed patient debug logs, returns generic errors for unexpected failures, and marks responses `Cache-Control: no-store`.
- Commercial mode disables voicemail recording, transcription callbacks, inbound SMS, outbound appointment texts, and OpenAI-based phrasing and doctor-name extraction. Callers who need voicemail or billing help are directed to the front desk. The main server still uses local Ollama for menu intent and Twilio for speech recognition.
- Both server variants use the same safeguards. The API key prefix and several raw speech and phone debug prints were removed.

## Before taking real patient calls

- Confirm the clinic's risk analysis and vendor agreements cover the actual Twilio account, speech recognition configuration, and ingress. If using ngrok, verify the approved setup and that request inspection and replay do not retain patient data. [HHS risk analysis guidance](https://www.hhs.gov/hipaa/for-professionals/security/guidance/guidance-risk-analysis/index.html) · [Twilio webhook security](https://www.twilio.com/docs/usage/security)
- Verify volume and backup encryption, staff access and audit procedures, record retention, and incident response. Restrict old logs and recordings and review them with the clinic’s privacy lead.
- Test a signed call end to end, confirm unsigned callbacks are rejected, and check the ingress, Twilio console, and application logs for unexpected patient data. Verify caller identity before disclosing or changing an appointment under the clinic’s approved policy.

See [the HIPAA compliance plan](HIPPA%20complaint.md) for additional deployment and clinic responsibilities.
