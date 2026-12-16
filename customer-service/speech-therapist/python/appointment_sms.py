"""Send patient notifications after an appointment change is saved."""

import os

from twilio.base.exceptions import TwilioRestException


def send_patient_text(client, sender, recipient, body, logger):
    if os.getenv("APP_MODE") == "commercial":
        return
    if not sender or not recipient:
        logger.error("Appointment text skipped because the sender or recipient is missing.")
        return
    try:
        client.messages.create(body=body, from_=sender, to=recipient)
    except TwilioRestException as exc:
        logger.error("Twilio rejected an appointment text (HTTP %s, code %s).", exc.status, exc.code)
    except Exception as exc:
        logger.error("Appointment text request failed (%s).", type(exc).__name__)
