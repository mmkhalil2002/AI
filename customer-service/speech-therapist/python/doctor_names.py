"""Match spoken provider names against the clinic's doctor list."""

from difflib import SequenceMatcher
import re
import unicodedata
from functools import lru_cache
from caller_details import clean_name


TITLES = {"dr", "doctor", "doc", "docor", "docter"}
FILLERS = {"the", "and", "can", "could", "want", "would", "like", "please", "with", "see", "book"}
@lru_cache(maxsize=2048)
def spelling_variants(part):
    """Generate alternate English spellings from the roster, without a name list."""
    if len(part) < 3:
        return ()
    simplified = re.sub(r"(.)\1+", r"\1", part)
    variants = {simplified, _sound_spelling(part)}
    for text in (part, simplified):
        if text.startswith(("e", "i")):
            variants.add(("i" if text[0] == "e" else "e") + text[1:])
        if text.endswith("ah"):
            variants.add(text[:-1])
        if text.endswith("a"):
            variants.add(text + "h")
        variants.add(re.sub(r"i(?=[^aeiou]$)", "ee", text))
    return tuple(sorted(v for v in variants if len(v) >= 3 and v != part))
DOCTOR_LIST_HINTS = "list, list the doctor, list the doctors, more doctors, more"


def doctor_list_request(speech):
    words = re.findall(r"[^\W\d_]+", speech.casefold())
    request = " ".join(word for word in words if word not in {"please", "the", "me", "can", "you", "could"})
    if request in {"more", "more doctors", "next", "next doctors", "next page"}:
        return "more"
    if request in {
        "list", "list doctor", "list doctors", "list of doctors",
        "doctor list", "doctors", "read doctors", "who are doctors",
    }:
        return "list"
    return None


def name_parts(text):
    text = "".join(c for c in unicodedata.normalize("NFD", text.casefold())
                   if not unicodedata.combining(c))
    return tuple(word for word in re.findall(r"[^\W\d_]+", text) if word not in TITLES)


def doctor_name_hints(names):
    phrases = []
    for name in names:
        parts = name_parts(name)
        phrases.extend((name, " ".join(parts), *parts))
        phrases.extend(" ".join(part.upper()) for part in parts if len(part) >= 2)
        for i, part in enumerate(parts):
            if len(part) >= 5:
                prefix = _sound_spelling(part)[:3]
                phrases.extend((part[:4].title(), prefix.title()))
                if re.match("k[aou]", prefix):
                    phrases.append("C" + prefix[1:])
            for variant in spelling_variants(part):
                phrases.append(variant)
                phrases.append(" ".join((*parts[:i], variant, *parts[i + 1:])))
    return ", ".join(dict.fromkeys(phrase for phrase in phrases if phrase))


def spoken_doctor_choice(speech, choices):
    numbers = "one two three four five six seven eight nine".split()
    answer = re.fullmatch(r"(?:(?:option|number) )?([1-9]|[a-z]+)(?: please)?", speech.strip().lower().rstrip(".!?"))
    if not answer:
        return None
    word = answer[1]
    digit = str(numbers.index(word) + 1) if word in numbers else word
    return choices.get(digit)


def _sound_spelling(text):
    # Keep vowels when comparing clipped names, e.g. Cal and Khal.
    text = text.replace("ph", "f").replace("kh", "k").replace("ck", "k")
    return re.sub(r"c(?=[aou])", "k", text)


def _sound_key(text):
    return re.sub(r"(.)\1+", r"\1", re.sub("[aeiou]", "", _sound_spelling(text)))


def _similarity(word, part):
    if word == part:
        return 1.0
    if word in spelling_variants(part):
        return 0.96
    if len(word) >= 3 and word in part:
        return 0.75 + 0.2 * len(word) / len(part)
    heard, target = _sound_spelling(word), _sound_spelling(part)
    if len(heard) >= 3 and target.startswith(heard):
        return 0.72 + 0.2 * len(heard) / len(target)
    if min(len(word), len(part)) < 3 or max(len(word), len(part)) < 4:
        return 0.0
    ratio = SequenceMatcher(None, word, part).ratio()
    left, right = _sound_key(word), _sound_key(part)
    if min(len(left), len(right)) >= 2:
        sound = SequenceMatcher(None, left, right).ratio()
        ratio = 0.75 * ratio + 0.25 * sound
    for variant in spelling_variants(part):
        if len(variant) >= 4 and len(word) >= 4:
            alternate = SequenceMatcher(None, word, variant.casefold()).ratio()
            if alternate >= 0.8:
                ratio = max(ratio, alternate * 0.95)
    return ratio if ratio >= 0.70 else 0.0


def _doctor_score(spoken, parts):
    # Count each spoken word and each name component at most once.
    pairs = sorted(
        ((_similarity(word, part), word, part) for word in spoken for part in parts),
        reverse=True,
    )
    used_words, used_parts = set(), set()
    score = 0.0
    for weight, word, part in pairs:
        if weight and word not in used_words and part not in used_parts:
            score += weight
            used_words.add(word)
            used_parts.add(part)
    return score


def rank_doctors(speech, doctors):
    """Return every doctor and their match score, highest first (0–100)."""
    roster = {key: name_parts(name) for key, name in doctors.items()}
    known = {part for parts in roster.values() for part in parts}
    words = [word for word in name_parts(speech) if word not in FILLERS or word in known]
    spoken = set(words)
    if len(words) >= 2:
        spelling = clean_name(" ".join(words)).casefold()
        if spelling.isalpha():
            spoken = {spelling}
    scores = []
    joined = "".join(words)
    for key, parts in roster.items():
        if spoken == {"".join(parts)}:
            score = 100.0
        elif joined and joined in (*parts, "".join(parts)):
            score = 100.0
        else:
            score = 100 * _doctor_score(spoken, set(parts)) / max(1, len(spoken))
        scores.append((key, score))
    return sorted(scores, key=lambda item: item[1], reverse=True)


def matching_doctors(speech, doctors):
    ranked = rank_doctors(speech, doctors)
    best = ranked[0][1] if ranked else 0
    if not best:
        # A clipped initial can narrow the menu, never select a doctor alone.
        words = name_parts(speech)
        if len(words) == 1 and len(words[0]) == 1:
            choices = [key for key, name in doctors.items()
                       if any(part.startswith(words[0]) for part in name_parts(name))]
            if len(choices) > 1:
                return choices
        return []
    return [key for key, score in ranked if score == best]


def doctor_pair_prompt(names):
    return (f"Did you mean {names[0]} or {names[1]}? "
            f"Say the {distinguishing_name(names)}, or press 1 for the first or 2 for the second.")


def distinguishing_name(names):
    parts = [name_parts(name) for name in names]
    if all(len(name) > 1 for name in parts):
        if len({name[-1] for name in parts}) == 1 and len({name[0] for name in parts}) > 1:
            return "first name"
        if len({name[0] for name in parts}) == 1 and len({name[-1] for name in parts}) > 1:
            return "last name"
    return "full name"
