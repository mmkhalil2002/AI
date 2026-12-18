"""Send a brief text after a successful appointment change."""

import os
import re

from twilio.http.http_client import TwilioHttpClient
from twilio.rest import Client


def send_appointment_text(recipient, action, logger):
    message = {
        "booked": "Your appointment is confirmed.",
        "rescheduled": "Your appointment has been rescheduled.",
        "cancelled": "Your appointment has been cancelled.",
    }[action]

    sid = os.getenv("TWILIO_ACCOUNT_SID")
    token = os.getenv("TWILIO_AUTH_TOKEN")
    sender = os.getenv("TWILIO_NUMBER")
    if not all((sid, token, sender, re.fullmatch(r"\+[1-9][0-9]{6,14}", recipient or ""))):
        logger.warning("Appointment text skipped because messaging settings or the recipient are missing or invalid.")
        return

    try:
        client = Client(sid, token, http_client=TwilioHttpClient(timeout=5))
        client.messages.create(
            from_=sender,
            to=recipient,
            body=message,
        )
    except Exception:
        logger.warning("Appointment text delivery request failed.")
