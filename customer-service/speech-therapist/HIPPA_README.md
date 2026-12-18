# HIPAA safeguards for the speech therapy receptionist

## Server setup

Set `PATIENT_DATA_DIR=./EpicTherapist` in `config/.env-common`. The path is relative to the project root and the directory is created at startup. Git ignores the entire EpicTherapist directory. Use an encrypted volume with access limited to the service account and authorized staff. The directory holds one database, `appointments.sqlite3`, for customer records, appointments, and the client ID.

Each appointment links to its patient through the `customer_key` foreign key. A patient can have any number of appointments. On upgrade, the server links existing appointments using the same phone number and date of birth used for bookings.

Set `TWILIO_AUTH_TOKEN` and `TWILIO_VOICE_WEBHOOK_URL` in `config/.env-credentials`. The URL must be the public HTTPS URL Twilio uses, ending in `/voice` or `/voice/`, with no query string. Install updated dependencies using the project's init script, then start the server. The server uses Waitress on `127.0.0.1:5000`, so the HTTPS ingress or tunnel must forward to that local address.

The safeguards apply to every startup. Use synthetic data and a test number for test calls.
For a clinic deployment, replace the test values in the private `config/.env-credentials` with the clinic’s Twilio account, auth token, and webhook URL. If you use ngrok, use the clinic’s approved tunnel settings too. Set `PATIENT_DATA_DIR` to the clinic’s separate storage directory, restart the server, and point the clinic’s Twilio number to the matching HTTPS webhook. Update the business ID and patient directory in `config/.env-common`. Exported Twilio settings take precedence over the credentials file.

## Client database switch

Set a stable `BUISNESS_ID=epic-therapist` in `config/.env-common`. At startup, the server compares it with the ID in SQLite. A match keeps the records, so a token rotation or webhook change only affects routing. A different ID deletes all customer and appointment rows in the selected database, including cancelled appointments, and records the new ID in the same transaction. The app creates no archive. A missing or invalid ID stops startup before opening patient records.

On first startup with an existing unmarked database, verify that the directory belongs to the configured client. The server assigns the ID and imports `customers.json` from that directory if present. It removes the old JSON file after the import commits. Change the ID only after confirming the clinic has authorized deletion. The reset applies to the selected `PATIENT_DATA_DIR`. Old directories, external backups, and vendor records require separate handling.

## What the server enforces

- The server checks the Twilio signature on every voice POST before handling caller data. The check uses the configured public HTTPS origin and the received route, independent of forwarded host headers.
- The server suppresses detailed patient debug logs, returns generic errors for unexpected failures, and marks responses `Cache-Control: no-store`.
- The server disables voicemail recording, transcription callbacks, inbound SMS, and OpenAI-based phrasing and doctor-name extraction. Callers who need voicemail or billing help are directed to the front desk. The main server still uses local Ollama for menu intent and Twilio for speech recognition.

## Appointment texts

After a booking, reschedule, or cancellation is saved, the app sends a short confirmation to the patient’s phone using the Twilio credentials and number in `config/.env-credentials`. For example, a new booking sends “Your appointment is confirmed.” The text leaves out the patient’s name, doctor, date, and time. Delivery failures are logged without the phone number or message body, and the saved appointment change still stands.
- Both server variants use the same safeguards. The API key prefix and several raw speech and phone debug prints were removed.

## Before taking real patient calls

- Confirm the clinic's risk analysis and vendor agreements cover the actual Twilio account, speech recognition configuration, and ingress. If using ngrok, verify the approved setup and that request inspection and replay do not retain patient data. [HHS risk analysis guidance](https://www.hhs.gov/hipaa/for-professionals/security/guidance/guidance-risk-analysis/index.html) · [Twilio webhook security](https://www.twilio.com/docs/usage/security)
- Verify volume and backup encryption, staff access and audit procedures, record retention, and incident response. Restrict old logs and recordings and review them with the clinic’s privacy lead.
- Test a signed call end to end, confirm unsigned callbacks are rejected, and check the ingress, Twilio console, and application logs for unexpected patient data. Verify caller identity before disclosing or changing an appointment under the clinic’s approved policy.

See [the HIPAA compliance plan](HIPPA%20complaint.md) for additional deployment and clinic responsibilities.
