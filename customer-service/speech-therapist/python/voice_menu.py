"""Recognize spoken choices at the receptionist's main menu."""

import re


MENU_CHOICES = {
    "1": r"\b(?:book(?:ing)?|schedule|schedul(?:ing)|arrange|reserve|set up|make|get)\b",
    "2": r"\b(?:cancel(?:l?ing|l?ation|led|ed)?|cance|call off|drop)\b",
    "3": r"\b(?:reschedul\w*|reshedul\w*|rehedul\w*|re schedule|rebook\w*|chang(?:e|ing)|move|postpone|push back|switch|bring forward)\b",
    "4": r"\b(?:billing|front desk|credit card|payment card|card on file|update (?:my |the )?card)\b",
    "5": r"\b(?:voice ?mail|leave (?:a )?message)\b",
}


def spoken_menu_choice(speech):
    """Return a menu digit, an empty string to reprompt, or None for unknown speech."""
    spoken = " ".join(re.findall(r"[a-z]+", speech.lower().replace("’", "'").replace("'", "")))
    if not spoken:
        return None
    if re.search(r"\b(?:dont|do not|didnt|did not|not|never)\b", spoken):
        return ""

    # A short menu reply may contain only the final word of the request.
    if re.fullmatch(r"(?:(?:an?|and|new|please|shedule|schedule) )*appoint(?:ment|net)s?(?: please)?", spoken):
        return "1"

    # Generic verbs need an appointment or visit nearby to express booking intent.
    appointment = r"\b(?:appoint\w*|appontment|visit|session|time slot|reservations?)\b"
    choices = {
        choice for choice, pattern in MENU_CHOICES.items()
        if re.search(pattern, spoken)
    }
    explicit_booking = re.search(r"\b(?:book(?:ing)?|schedule|scheduling|arrange|reserve|set up)\b", spoken)
    if "1" in choices and not explicit_booking and (len(choices) > 1 or not re.search(appointment, spoken)):
        choices.remove("1")
    if "4" in choices:
        choices.discard("3")  # For example, "change my credit card."
    if not choices and re.search(r"\breservations?\b", spoken):
        return "1"
    return choices.pop() if len(choices) == 1 else "" if choices else None
