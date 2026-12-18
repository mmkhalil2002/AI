"""Patient-data safeguards shared by both receptionist servers."""

import os
from pathlib import Path
from urllib.parse import urlsplit

from flask import abort, request
from dotenv import dotenv_values
from twilio.request_validator import RequestValidator
from werkzeug.exceptions import HTTPException


def configure_patient_data_protection(app):
    webhook = urlsplit(os.getenv("TWILIO_VOICE_WEBHOOK_URL", ""))
    token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    if (webhook.scheme != "https" or not webhook.hostname or webhook.username is not None
            or webhook.path not in {"/voice", "/voice/"} or webhook.query or webhook.fragment
            or not token):
        raise RuntimeError("The receptionist requires an HTTPS /voice URL and TWILIO_AUTH_TOKEN.")
    root = Path(__file__).resolve().parents[1]
    configured_dir = dotenv_values(root / "config" / ".env-common",
                                   encoding="utf-8-sig").get("PATIENT_DATA_DIR")
    if not configured_dir:
        raise RuntimeError("Set PATIENT_DATA_DIR in config/.env-common.")
    data_dir = (root / configured_dir).resolve()
    if data_dir.is_relative_to(root) and not data_dir.is_relative_to(root / "EpicTherapist"):
        raise RuntimeError("Use the Git-ignored EpicTherapist directory or a folder outside the repository.")
    data_dir.mkdir(parents=True, exist_ok=True)

    origin = f"https://{webhook.netloc}"
    validator = RequestValidator(token)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

    @app.before_request
    def verify_twilio_callback():
        if request.path in {"/sms", "/transcription"}:
            abort(404)
        if request.method != "POST" or request.path not in {"/voice", "/voice/"}:
            return
        if request.mimetype != "application/x-www-form-urlencoded" or request.query_string:
            abort(403)
        signature = request.headers.get("X-Twilio-Signature", "")
        if not signature or not validator.validate(origin + request.path, request.form, signature):
            app.logger.warning("Rejected voice callback with an invalid signature.")
            abort(403)

    @app.after_request
    def prevent_response_storage(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(Exception)
    def log_request_failure(error):
        if isinstance(error, HTTPException):
            return error
        app.logger.error("The receptionist could not process a request.")
        return "Request failed.", 500

    return data_dir

def run_receptionist(app):
    from waitress import serve

    serve(app, host="127.0.0.1", port=5000, threads=1)
