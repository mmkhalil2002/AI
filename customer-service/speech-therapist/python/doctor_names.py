"""Match spoken provider names against the clinic's doctor list."""

from difflib import SequenceMatcher
import re


TITLES = {"dr", "doctor", "doc", "docor", "docter"}
FILLERS = {"the", "and", "can", "could", "want", "would", "like", "please", "with", "see", "book"}
NAME_VARIANTS = {"sarah": ("Sara",), "sara": ("Sarah",)}


def name_parts(text):
    return tuple(word for word in re.findall(r"[^\W\d_]+", text.casefold()) if word not in TITLES)


def doctor_name_hints(names):
    phrases = [phrase for name in names for phrase in (name, *name_parts(name))]
    phrases.extend(variant for name in names for part in name_parts(name) for variant in NAME_VARIANTS.get(part, ()))
    return ", ".join(dict.fromkeys(phrase for phrase in phrases if phrase))


def matching_doctors(speech, doctors):
    spoken = set(name_parts(speech)) - FILLERS
    names = {key: set(name_parts(name)) for key, name in doctors.items()}

    # Prefer the doctor with the strongest exact match, such as a full name
    # over a shared surname.
    scores = {key: len(parts & spoken) for key, parts in names.items()}
    best = max(scores.values(), default=0)
    matches = [key for key, score in scores.items() if score == best]
    if best:
        return matches

    # A clipped name or transcription error can still narrow the list.
    return [
        key for key, parts in names.items()
        if any(
            (len(word) >= 3 and part.startswith(word))
            or (len(word) >= 4 and len(part) >= 4 and SequenceMatcher(None, word, part).ratio() >= 0.8)
            for word in spoken for part in parts
        )
    ]


def distinguishing_name(names):
    parts = [name_parts(name) for name in names]
    if all(len(name) > 1 for name in parts):
        if len({name[-1] for name in parts}) == 1 and len({name[0] for name in parts}) > 1:
            return "first name"
        if len({name[0] for name in parts}) == 1 and len({name[-1] for name in parts}) > 1:
            return "last name"
    return "full name"
