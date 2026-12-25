"""Normalize names and dates transcribed by the phone provider."""

from calendar import month_abbr, month_name
from datetime import date
import re
import string
import unicodedata


NAME_HINTS = (
    "Alaa,Khalil,K H A L I L,Omar,Mohamed,M O H A M E D,Mohammed,Muhammad,Mohammad,Ahmed,Ali,Fatima,"
    "Hassan,Hussein,Yusuf,Mariam,Amira,Samir,Nour,"
    "Chen,Li,Wang,Zhang,Liu,Wei,Mei,Xiao,Lin,Nguyen,Kim,"
    "Sato,Suzuki,Tanaka,Yuki,Kenji,Patel,Singh,Garcia,Martinez"
)
BIRTH_DATE_KEYPAD_PROMPT = "Enter two digits for the month, two for the day, and two or four for the year, then press pound."
BIRTH_DATE_PROMPT = "Please say your date of birth, pausing briefly between month, day, and year. " + BIRTH_DATE_KEYPAD_PROMPT
BIRTH_DATE_SPEECH_TIMEOUT = 8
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


def _birth_date_candidates(month, day, year, year_length):
    years = (1900 + year, 2000 + year) if year_length == 2 else (year,)
    candidates = []
    for full_year in years:
        try:
            value = date(full_year, month, day)
        except ValueError:
            continue
        if date(1900, 1, 1) <= value <= date.today():
            candidates.append(value)
    return tuple(candidates)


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
    text = speech.strip().rstrip(".!?")
    if not re.fullmatch(r"[0-9]+(?:[\s-]+[0-9]+)*", text):
        return ()
    parts = re.split(r"[\s-]+", text)
    if len(parts) > 1 and not all(len(part) == 1 for part in parts):
        return ()
    digits = "".join(parts)
    if not 4 <= len(digits) <= 8:
        return ()
    if len(digits) == 4 and 1900 <= int(digits) <= date.today().year:
        return ()
    options = []
    for year_length in (2, 4):
        year = digits[-year_length:]
        for month_length in (1, 2):
            day_length = len(digits) - year_length - month_length
            if day_length not in (1, 2):
                continue
            month = digits[:month_length]
            day = digits[month_length:month_length + day_length]
            for candidate in _birth_date_candidates(int(month), int(day), int(year), year_length):
                if candidate not in options:
                    options.append(candidate)
    return tuple(options)


def keypad_birth_date_options(digits):
    if re.fullmatch(r"[0-9]{6}|[0-9]{8}", digits):
        return _birth_date_candidates(int(digits[:2]), int(digits[2:4]), int(digits[4:]), len(digits) - 4)
    return compact_birth_date_options(digits)


def _spoken_date_text(speech):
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
    return re.sub(r"\b(\d+)\s*(?:st|nd|rd|th|d)\b", r"\1", text, flags=re.I)


def spoken_birth_date_options(speech):
    text = _spoken_date_text(speech)
    options = compact_birth_date_options(text)
    if options:
        return options
    parts = re.split(r"[\s/.,;:'’-]+", text)
    # Speech recognition can join the day and year, or split the year into digits.
    if len(parts) == 2 and re.fullmatch(r"[0-9]{3,4}", parts[1]):
        parts = [parts[0], parts[1][:-2], parts[1][-2:]]
    elif len(parts) == 4 and all(re.fullmatch(r"[0-9]", part) for part in parts[2:]):
        parts = [parts[0], parts[1], parts[2] + parts[3]]
    elif len(parts) == 2 and re.fullmatch(r"[0-9]{3,4}", parts[0]) and re.fullmatch(r"[0-9]{2}", parts[1]):
        return compact_birth_date_options("".join(parts))
    if len(parts) == 3 and re.fullmatch(r"[0-9]{1,2}", parts[1]) and re.fullmatch(r"[0-9]{2}", parts[2]):
        month = int(parts[0]) if re.fullmatch(r"[0-9]{1,2}", parts[0]) else MONTH_NUMBERS.get(parts[0].casefold())
        if month:
            return _birth_date_candidates(month, int(parts[1]), int(parts[2]), 2)
    repaired = repair_birth_date(text)
    if repaired and re.search(r"(?:^|[\s/.,;:-])[0-9]{2}$", text):
        return _birth_date_candidates(repaired.month, repaired.day, repaired.year % 100, 2)
    return (repaired,) if repaired else ()


def normalize_birth_date(speech):
    """Convert common spoken numeric dates to unambiguous month/day/year text."""
    text = _spoken_date_text(speech)
    parts = re.split(r"[\s/.,;:\-]+", text)
    if not all(part.isdecimal() for part in parts):
        # Also handle month names with a spoken year such as "December 11 nineteen sixty-five".
        text = re.sub(r"\b(\d{1,2}\s+)(19|20)\s+(\d{2})$", r"\1\2\3", text)
        named = re.fullmatch(r"([a-z]+)[ .,-]+(\d{1,2})[ .,'’-]+(\d{2}|\d{4})", text, re.I)
        if named and named[1].lower() in MONTH_NUMBERS:
            return _birth_date_text(MONTH_NUMBERS[named[1].lower()], int(named[2]), int(named[3]), len(named[3]))
        return text
    if len(parts) in (6, 8) and all(len(part) == 1 for part in parts):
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


_LETTER_WORDS = {
    "ay": "a", "bee": "b", "see": "c", "sea": "c", "dee": "d",
    "ee": "e", "eff": "f", "gee": "g", "aitch": "h", "haitch": "h",
    "eye": "i", "jay": "j", "kay": "k", "el": "l", "ell": "l",
    "em": "m", "en": "n", "oh": "o", "0": "o", "pee": "p",
    "cue": "q", "are": "r", "ess": "s", "tee": "t", "you": "u",
    "vee": "v", "ex": "x", "why": "y", "zee": "z", "zed": "z",
}
_HINTED_NAMES = {name.casefold() for name in NAME_HINTS.split(",")}


def _spelled_name(text):
    parts = re.split(r"[\s.,–—-]+", text.strip(" .!?,").casefold())
    if len(parts) < 2:
        return None
    letters = [_LETTER_WORDS.get(part, part) for part in parts]
    if len(parts) >= 3 and all(len(letter) == 1 and letter.isalpha() for letter in letters):
        return "".join(letters).title()
    # The recognizer may join adjacent letters into chunks like "MO H A MED".
    # A chunk like "IL" can follow spoken letters such as "kay" and "ell".
    for joined in ("".join(parts), "".join(letters)):
        if joined in _HINTED_NAMES:
            return joined.title()
    return None


def clean_name(speech):
    text = unicodedata.normalize("NFC", speech).replace("’", "'").strip()
    text = re.sub(r"^(?:it's spelled|spelled|i spell it)\s*[:,]?\s+", "", text, flags=re.I)
    text = re.sub(r"^(?:my (?:first |last )?name is|this is|i am|i'm|it is|it's)\s+", "", text, flags=re.I)
    text = re.sub(r"^(?:spelled|spelling)[: ,]+", "", text, flags=re.I)
    spelled = _spelled_name(text)
    if spelled:
        return spelled
    punctuation = "".join(char for char in string.punctuation if char not in "'-")
    if re.fullmatch(r"[a-z](?:[\s.,-]+[a-z]){1,}[.!?]?", text, re.I):
        return "".join(char for char in text if char.isalpha()).title()
    parts = text.translate(str.maketrans("", "", punctuation)).split()
    if len(parts) > 1 and all(len(part) == 1 and part.isalpha() for part in parts):
        return "".join(parts).title()
    return " ".join(parts)


def first_name_choices(raw):
    """Suggest a unique one-letter alternative only for explicit spelling."""
    heard = _spelled_name(raw)
    if not heard or len(heard) < 4 or heard.casefold() in _HINTED_NAMES:
        return None
    alternatives = [name for name in _HINTED_NAMES if name.isalpha()
                    and len(name) == len(heard)
                    and sum(a != b for a, b in zip(name, heard.casefold())) == 1]
    if len(alternatives) == 1:
        return alternatives[0].title(), heard
    return None


DETAIL_PROMPTS = {
    "first_name": "Please say or spell your first name.",
    "last_name": "Please say or spell your last name.",
    "address": "Please say your full address, including city and ZIP code.",
}


def correction_fields(answer, digit="", choosing=False):
    """Return selected details once each in the normal collection order."""
    answer = answer.casefold()
    if digit:
        if not choosing or not re.fullmatch("[123]{1,3}", digit):
            return ()
        return tuple(field for i, field in enumerate(DETAIL_PROMPTS, 1) if str(i) in digit)
    if re.search(r"\b(?:all three|everything|all of them)\b", answer) or answer == "all":
        return tuple(DETAIL_PROMPTS)
    selected = set()
    if re.search(r"\b(?:both names|full name|my name)\b", answer):
        selected.update(("first_name", "last_name"))
    for field, pattern, number in (
        ("first_name", r"first|given", "one|1"),
        ("last_name", r"last|family|surname", "two|2"),
        ("address", r"address|street|zip|city", "three|3"),
    ):
        if re.search(rf"\b(?:{pattern})\b", answer) or (choosing and re.search(rf"\b(?:{number})\b", answer)):
            selected.add(field)
    return tuple(field for field in DETAIL_PROMPTS if field in selected)


def valid_name(name, maximum):
    return (
        0 < len(name) <= maximum and name[0].isalpha()
        and all(char in " '-" or unicodedata.category(char)[0] in "LM" for char in name)
    )
