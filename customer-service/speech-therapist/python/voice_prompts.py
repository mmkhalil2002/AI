"""Format text for the receptionist to read aloud."""

import re


ZIP_CODE = re.compile(r"(?<=[\s,])([0-9]{5})(?:-([0-9]{4}))?(?=[.,]?\s*$)")
DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
MENU_HINTS = "book,schedule,cancel,change,reschedule,billing,update card,voicemail,leave a message"


def receptionist_greeting(clinic_name, billing_help):
    return (
        f"Thank you for calling {clinic_name}. "
        "I can help you book, cancel, or reschedule an appointment, or take a voicemail. "
        f"{billing_help} How can I help you today?"
    )


def spoken_address(address):
    def speak_zip(match):
        return ", ".join(
            " ".join(DIGIT_WORDS[int(digit)] for digit in group)
            for group in match.groups() if group
        )

    return ZIP_CODE.sub(speak_zip, address).rstrip(" .,")
