"""Format text for the receptionist to read aloud."""

import re


ZIP_CODE = re.compile(r"(?<=[\s,])([0-9]{5})(?:-([0-9]{4}))?(?=[.,]?\s*$)")
DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
MENU_HINTS = "book,schedule,cancel,change,reschedule,billing,update card,voicemail,leave a message"


def receptionist_services():
    return (
        "I can help you book, cancel, or reschedule an appointment. "
        "For billing or card updates, please contact our front desk. "
        "How can I help you today?"
    )


def spoken_address(address):
    def speak_zip(match):
        return ", ".join(
            " ".join(DIGIT_WORDS[int(digit)] for digit in group)
            for group in match.groups() if group
        )

    return ZIP_CODE.sub(speak_zip, address).rstrip(" .,")
