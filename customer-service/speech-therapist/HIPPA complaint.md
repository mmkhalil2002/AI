# HIPAA compliance plan for the speech therapy receptionist

**Reviewed December 14, 2026.** This is a source-code review and remediation plan. The clinic still needs to verify the deployed configuration, vendor agreements, and operating procedures before approving the app for real patient calls. Use synthetic data for testing in the meantime.

## What information is in scope

You identified names, birth dates, addresses, and doctors’ names as the information you have. A doctor’s name in a public directory can be shared as directory information. A patient’s name, birth date, or home address linked to their appointment or chosen doctor can be protected health information when handled by a HIPAA covered entity or business associate. That can apply to scheduling even when the app collects no diagnoses or clinical notes. If the address is the clinic’s public address, that address is directory information too. [HHS Privacy Rule guidance](https://www.hhs.gov/hipaa/for-professionals/privacy/guidance/standards-privacy-individually-identifiable-health-information/index.html)

The code can also receive caller phone numbers and speech from Twilio and process voicemail when that flow is enabled. Verify which features run in production and what the app or its vendors retain. For each patient field, document why it is needed and remove collection that the scheduling workflow can do without.

## Development and commercial modes

Use an explicit `APP_MODE` setting with two values. The mode should show at startup without exposing configuration secrets.

| | Development (`APP_MODE=development`) | Commercial (`APP_MODE=commercial`) |
| --- | --- | --- |
| Calls and data | Use synthetic patient records and a separate test number, if live call testing is needed. | Route the clinic’s phone number to the approved production webhook. Use only the patient fields needed for booking and verification. |
| Accounts and storage | Use test credentials and separate local data, logs, and backups. Stub outbound messages by default. | Use dedicated credentials, approved vendor accounts, encrypted storage, and restricted staff access. |
| Logging | Allow extra diagnostics with synthetic data. Keep credentials out of all logs. | Log operational events and security audit events. Keep speech transcripts, patient identifiers, and keypad input out of application logs. |
| Startup | Bind locally by default. Enable a public test tunnel explicitly when needed. | Use a production server and approved HTTPS ingress. Validate Twilio callback signatures. Refuse startup if required configuration is missing. |

Use separate configuration files, secrets, storage paths, and Twilio numbers so test calls and production records stay isolated. Keep voicemail transcription and recording-link SMS disabled in commercial mode until their replacements are approved. Require an explicit setting to start either mode and reject unknown values. Before enabling the commercial phone number, complete the launch checks below and record the clinic’s approval.

## What needs to change first

| Priority | Finding in the repository | Change before handling patient data |
| --- | --- | --- |
| 1 | The voice server logs incoming speech, phone numbers, keypad entries, and dates of birth in several paths. One helper logs a prefix of the OpenAI API key. | Replace these messages with structured events that contain only the outcome and a restricted correlation ID. Check console output, server logs, exception handling, and vendor dashboards. Restrict existing logs and have the clinic assess prior exposure. Review whether credentials need rotation. |
| 2 | The voicemail callback sends a transcript and recording URL to administrator phones by SMS. | Disable this flow pending review. If voicemail is needed, use an approved recording and transcription setup, require authentication for media access, and present voicemail in a staff portal with individual logins. Assess applicable recording notice or consent requirements. If SMS is retained for notifications, use a generic message with no patient or appointment details. Review existing texts, recordings, and access with the privacy lead. |
| 3 | The Flask voice, SMS, and transcription routes have no Twilio request-signature validation in the reviewed server. The app starts Flask’s development server on all interfaces. | Validate Twilio signatures on every enabled callback using the SDK and the exact external URL, including the query string where applicable. Reject invalid requests before processing. Put a production WSGI server behind a controlled HTTPS ingress. Restrict direct access to port 5000 and disable request-body capture and replay on the ingress. |
| 4 | The deployment uses Twilio speech recognition, an ngrok tunnel, and local Ollama. The code also contains OpenAI helpers, including a doctor-name fallback that takes caller speech. | Map where each feature sends data. Obtain signed business associate agreements (BAAs) where required and verify the exact account, features, models, and retention settings under each agreement. Disable outbound OpenAI paths that can receive patient data unless the specific deployment is approved. Keep Ollama local, restrict access to it, and verify its logging and network behavior. |
| 5 | Customer records are stored in `customers.json`, and appointments are stored in SQLite. These files can also be copied to backups or a second computer. | Move patient data to managed, encrypted storage with restricted service-account and staff access. Keep databases, exports, and backups outside source control and shared folders. Encrypt and test backups, document retention and disposal, and inventory both computers if either can take calls. Review legacy customer fields and remove unnecessary data from the live schema after retention obligations are addressed. |

Repository evidence is in [the chat server](python/chat-speech_therapist_sqlite_server.py), [the alternate server](python/speech_therapist_sqlite_server.py), and [the deployment guide](config/README.md). Apply the safeguards to each server variant approved for deployment.

## Vendor and clinic decisions

- **Twilio.** Confirm which account or project will carry patient traffic and which Voice, Gather speech recognition, recording, transcription, and messaging features the signed BAA covers. Verify recording media authentication if recordings remain enabled. Test the selected features and settings in that account. [Eligible services](https://www.twilio.com/content/dam/twilio-com/global/en/other/hipaa/pdf/HIPAA-Eligible-Services.pdf) · [Webhook security](https://www.twilio.com/docs/usage/security) · [Recording controls](https://www.twilio.com/docs/configurations/recording-account-default-configuration-resource)
- **ngrok.** If retained for patient traffic, use its HIPAA add-on and sign the BAA. Verify production endpoint settings and make sure request inspection does not retain patient data. An approved HTTPS ingress can also serve this role. [ngrok security and BAAs](https://ngrok.com/security) · [Traffic inspection](https://ngrok.com/docs/gateway/security-dev-productivity/what-data-ngrok-can-see)
- **OpenAI and other service providers.** Keep patient data out of OpenAI requests unless the executed BAA covers the API project, features, and retention settings in use. Include hosting, backups, monitoring, support, and any remote administration in the vendor review. [OpenAI eligible products](https://help.openai.com/en/articles/20001069-hipaa-eligible-products-and-functionality) · [HHS cloud guidance](https://www.hhs.gov/hipaa/for-professionals/special-topics/health-information-technology/cloud-computing/index.html)
- **Clinic operations.** Determine the clinic’s and vendors’ HIPAA roles. Assign security and privacy responsibility, document the risk analysis, train staff, and set access and termination procedures. Use individual accounts, least privilege, and MFA for administrative access. Define patient verification before disclosing or changing appointments, including how authorized caregivers are handled. Set procedures for patient rights, communications preferences, incident reporting, and breach assessment. [HHS risk analysis guidance](https://www.hhs.gov/hipaa/for-professionals/security/guidance/guidance-risk-analysis/index.html) · [HHS Privacy Rule guidance](https://www.hhs.gov/hipaa/for-professionals/privacy/guidance/standards-privacy-individually-identifiable-health-information/index.html) · [HHS Breach Notification Rule](https://www.hhs.gov/hipaa/for-professionals/breach-notification/index.html)

## What to verify before launch

1. Document the path of caller audio, transcripts, phone numbers, birth dates, and appointment data through both the app and vendors. Record who can access each copy, where it is stored, and when it is deleted.
2. Run synthetic booking, cancellation, rescheduling, and voicemail tests on the exact production configuration. Inspect app logs, tunnel tooling, vendor consoles, messages, and backups for unexpected patient-data capture.
3. Verify that signed callbacks work and that missing or invalid signatures are rejected. Check that appointment information is disclosed only after the approved caller verification step.
4. Test restricted staff access, audit review, recovery from an encrypted backup, and failover to the second computer if it is part of production. Test that interrupted calls cannot cause duplicate appointments or an unauthorized disclosure.
5. Have the clinic’s privacy and security leads review the contracts, risk findings, test evidence, and incident procedures before authorizing real patient calls.
