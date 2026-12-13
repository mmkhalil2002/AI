"""Normalize names and dates transcribed by the phone provider."""

from calendar import month_abbr, month_name
from datetime import date
import re
import string
import unicodedata


NAME_HINTS = "Mohamed,Mohammed,Muhammad,Mohammad,Ahmed,Ali,Omar,Fatima,Khalil"
SMALL_NUMBERS = {
    word: number for number, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen".split()
    )
}
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
ORDINALS = dict(zip(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(),
    range(1, 21),
))
ORDINALS["thirtieth"] = 30
ORDINAL_WORDS = re.compile(r"\b(?:(twenty|thirty)[ -]+)?(" + "|".join(ORDINALS) + r")\b", re.I)
NUMBER_WORDS = re.compile(
    r"\b(?:" + "|".join(TENS) + r")(?:[ -]+(?:one|two|three|four|five|six|seven|eight|nine))?\b"
    r"|\b(?:" + "|".join(SMALL_NUMBERS) + r"|oh)\b",
    re.IGNORECASE,
)
MONTH_NUMBERS = {
    label.lower(): number
    for number in range(1, 13)
    for label in (month_name[number], month_abbr[number])
}


def _birth_date_text(month, day, year, year_length):
    if year_length == 2:
        today = date.today()
        year += today.year // 100 * 100
        if (year, month, day) > (today.year, today.month, today.day):
            year -= 100
    return date(year, month, day).strftime("%m/%d/%Y")


def repair_birth_date(speech):
    """Repair two observed ways the speech recognizer groups numeric dates."""
    text = re.sub(r"^(?:(?:um|uh|yeah|yes|ok(?:ay)?|well)[\s,.]+)+", "", speech.strip(), flags=re.I)
    parts = re.split(r"[\s/.,;:\-]+", text.rstrip(".!?"))
    if len(parts) == 1 and re.fullmatch(r"\d{4}", parts[0]) and not 1900 <= int(parts[0]) <= date.today().year:
        digits = parts[0]
        month, day, year = digits[0], digits[1], digits[2:]
    elif len(parts) == 2 and all(re.fullmatch(r"\d{2}", part) for part in parts):
        month_day, year = parts
        month, day = month_day
    elif len(parts) == 1 and re.fullmatch(r"\d{6}", parts[0]):
        digits = parts[0]
        month, day, year = digits[:2], digits[2:4], digits[4:]
    elif len(parts) == 2 and parts[1].isdecimal() and len(parts[1]) in (4, 6):
        month, rest = parts
        day, year = rest[:2], rest[2:]
    elif len(parts) == 3 and re.fullmatch(r"([0-9])\1\1", parts[1]):
        month, day, year = parts
        day = day[:2]
    else:
        return None
    if not re.fullmatch(r"\d{1,2}", month) or not re.fullmatch(r"\d{2}|\d{4}", year):
        return None
    try:
        repaired = _birth_date_text(int(month), int(day), int(year), len(year))
        mm, dd, yyyy = map(int, repaired.split("/"))
        value = date(yyyy, mm, dd)
        return value if date(1900, 1, 1) <= value <= date.today() else None
    except ValueError:
        return None


def compact_birth_date_options(speech):
    digits = speech.strip().rstrip(".!?")
    if not re.fullmatch(r"[0-9]{5}", digits):
        return ()
    options = []
    for split in (1, 2):
        month, day, year = digits[:split], digits[split:3], digits[3:]
        candidate = repair_birth_date(f"{int(month):02d}{int(day):02d}{year}")
        if candidate and candidate not in options:
            options.append(candidate)
    return tuple(options)


def normalize_birth_date(speech):
    """Convert common spoken numeric dates to unambiguous month/day/year text."""
    def number(match):
        tens, *ones = re.split(r"[ -]+", match[0].lower())
        if tens == "oh":
            return "0"
        return str(TENS.get(tens, SMALL_NUMBERS.get(tens, 0)) + (SMALL_NUMBERS[ones[0]] if ones else 0))

    text = ORDINAL_WORDS.sub(
        lambda match: str(TENS.get((match[1] or "").lower(), 0) + ORDINALS[match[2].lower()]),
        speech.strip().rstrip(".?!"),
    )
    text = NUMBER_WORDS.sub(number, text)
    parts = re.split(r"[\s/.,;:\-]+", text)
    if not all(part.isdecimal() for part in parts):
        # Also handle month names with a spoken year such as "December 11 nineteen sixty-five".
        text = re.sub(r"\b(\d{1,2}\s+)(19|20)\s+(\d{2})$", r"\1\2\3", text)
        named = re.fullmatch(r"([a-z]+)[ .,-]+(\d{1,2})[ .,'’-]+(\d{2}|\d{4})", text, re.I)
        if named and named[1].lower() in MONTH_NUMBERS:
            return _birth_date_text(MONTH_NUMBERS[named[1].lower()], int(named[2]), int(named[3]), len(named[3]))
        return text
    if len(parts) == 8 and all(len(part) == 1 for part in parts):
        parts = ["".join(parts[:2]), "".join(parts[2:4]), "".join(parts[4:])]
    elif len(parts) == 1 and len(parts[0]) == 8:
        digits = parts[0]
        parts = [digits[:2], digits[2:4], digits[4:]]
    elif len(parts) == 4 and parts[2] in ("19", "20") and len(parts[3]) == 2:
        parts = [parts[0], parts[1], parts[2] + parts[3]]
    if len(parts) == 3 and len(parts[0]) <= 2 and len(parts[1]) <= 2 and len(parts[2]) in (2, 4):
        month, day, year = map(int, parts)
        return _birth_date_text(month, day, year, len(parts[2]))
    return text


def clean_name(speech):
    text = unicodedata.normalize("NFC", speech).replace("’", "'")
    text = re.sub(r"^(?:my (?:first |last )?name is|this is|i am|i'm|it is|it's)\s+", "", text, flags=re.I)
    punctuation = "".join(char for char in string.punctuation if char not in "'-")
    parts = text.translate(str.maketrans("", "", punctuation)).split()
    if len(parts) > 1 and all(len(part) == 1 and part.isalpha() for part in parts):
        return "".join(parts).title()
    return " ".join(parts)


def valid_name(name, maximum):
    return (
        0 < len(name) <= maximum and name[0].isalpha()
        and all(char in " '-" or unicodedata.category(char)[0] in "LM" for char in name)
    )
