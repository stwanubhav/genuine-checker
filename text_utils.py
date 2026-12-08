"""Shared text normalization and rule-based spam/abuse filters for genuine-checker."""

import re

# Map common leetspeak characters to their corresponding letters.
_LEET_TRANSLATION = str.maketrans({
    "@": "a",
    "$": "s",
    "0": "o",
    "1": "i",
})

# Detect explicit URLs, invite links, and common domain patterns without matching decimals like 1.0.
_LINK_PATTERN = re.compile(
    r"(?:https?://\S+|www\.\S+|"
    r"\b(?:t\.me|wa\.me|bit\.ly|tinyurl\.com|youtu\.be|chat\.whatsapp\.com|discord\.gg)/\S*|"
    r"\b[a-z0-9-]+\.(?:com|in|org|net|edu|co|io|me|xyz|info|biz|ly|gg|tk|ml|ga|cf)(?:/\S*)?\b)",
    re.IGNORECASE,
)

# Curated Hindi/Hinglish and English profanity / abusive terms (matched at word boundaries).
PROFANITY_TERMS: tuple[str, ...] = (
    # Hindi / Hinglish profanity
    "aand", "aandu", "balatkar", "balatkari", "behen chod", "behenchod", "bhenchod",
    "beti chod", "betichod", "bhadva", "bhadve", "bhandve", "bhootni ke", "bhosad",
    "bhosadi", "bhosadi ke", "bhosdike", "bhosdi", "boobe", "chinaal", "chinal",
    "chodu", "chooche", "choochi", "choope", "choot", "chootia", "chootiya",
    "chuche", "chuchi", "chudaap", "chudai", "chude", "chut", "chutad", "chutadd",
    "chutan", "chutia", "chutiya", "gaand", "gaandfat", "gaandmasti", "gaandufad",
    "gand", "gandfattu", "gandu", "gashti", "gasti", "ghasti", "harami", "haramzada",
    "haramzade", "hijda", "hijra", "jhant", "jhantu", "kamine", "kaminey", "kanjar",
    "kutta", "kutti", "kuttiya", "lauda", "laude", "loda", "lode", "lodu", "lund",
    "maa ki chut", "madar chod", "madarchod", "madhavchod", "mc", "bc", "bkl", "mkc",
    "mutth", "mutthal", "raand", "randi", "randaap", "saala", "saali", "suar",
    "tatte", "tatti", "teri maa", "tharak", "tharki", "tu chuda",
    # English profanity / NSFW spam
    "anal", "anus", "apeshit", "arsehole", "asshole", "assmunch", "bastard", "bdsm",
    "bitch", "bitches", "blowjob", "bollocks", "boner", "boob", "boobs", "bukkake",
    "bullshit", "bunghole", "butthole", "camgirl", "camslut", "camwhore", "circlejerk",
    "clit", "clitoris", "clusterfuck", "cock", "cocks", "creampie", "cum", "cumming",
    "cumshot", "cunnilingus", "cunt", "deepthroat", "dick", "dildo", "dipshit",
    "doggy style", "doggystyle", "dominatrix", "douchebag", "ejaculation", "escort",
    "fag", "faggot", "fellatio", "fisting", "footjob", "fuck", "fucker", "fuckin",
    "fucking", "fucktard", "fucktards", "gangbang", "goatse", "handjob", "hentai",
    "hooker", "horny", "incest", "jack off", "jerk off", "jizz", "masturbate",
    "masturbating", "masturbation", "milf", "motherfucker", "nigga", "nigger",
    "nsfw", "nude", "nudity", "orgasm", "orgy", "paedophile", "pedophile", "penis",
    "piece of shit", "porn", "porno", "pornography", "pussy", "queef", "rape",
    "raping", "rapist", "rectum", "rimjob", "schlong", "semen", "sexcam", "shag",
    "shemale", "shit", "shitblimp", "shitty", "slut", "smut", "sodomize", "sodomy",
    "spunk", "strapon", "threesome", "tits", "titties", "tosser", "twat", "vagina",
    "wank", "wanker", "whore",
)

# Precompile a single alternation regex with word boundaries for fast profanity matching.
_PROFANITY_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(term) for term in sorted(PROFANITY_TERMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Normalize input message for consistent rules and model scoring.

    Steps:
    1. Lowercase
    2. Map @, $, 0, 1 to letters (a, s, o, i)
    3. Collapse 3+ consecutive repeated letters (e.g. 'heelllllo' -> 'heelo')
    4. Strip extra whitespace
    """
    if not text:
        return ""
    cleaned = text.lower().translate(_LEET_TRANSLATION)
    cleaned = re.sub(r"([a-z])\1{2,}", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


# Match greeting shorthand variants like gvn, GVN, G V N, g v n, g.v.n.
_ALWAYS_GENUINE_PATTERN = re.compile(
    r"\b(?:g+v+n+|g[\s._-]*v[\s._-]*n+)\b",
    re.IGNORECASE,
)


def is_always_genuine(raw_text: str, norm_text: str | None = None) -> bool:
    """Return True for explicitly whitelisted genuine coaching greetings like gvn / G V N."""
    if norm_text is None:
        norm_text = normalize_text(raw_text)
    return bool(_ALWAYS_GENUINE_PATTERN.search(norm_text) or _ALWAYS_GENUINE_PATTERN.search(raw_text))


def is_blocked_by_rules(raw_text: str, norm_text: str | None = None) -> tuple[bool, str | None]:
    """Check deterministic spam/abuse filters before calling the ML model.

    Returns (True, reason) if the message should be rejected with label=0,
    or (False, None) if it passes rule checks.
    """
    if norm_text is None:
        norm_text = normalize_text(raw_text)

    raw_stripped = raw_text.strip()
    if len(raw_stripped) < 2 or len(norm_text) < 2:
        return True, "too_short"

    # Check links on the raw text before leetspeak mapping alters digits in URLs.
    if _LINK_PATTERN.search(raw_stripped):
        return True, "link"

    # Match profanity on normalized text and with common intra-word obfuscators stripped.
    deobfuscated = re.sub(r"[._*`~-]+", "", norm_text)
    if _PROFANITY_PATTERN.search(norm_text) or _PROFANITY_PATTERN.search(deobfuscated):
        return True, "profanity"

    # Allow whitelisted greetings even if accompanied by celebratory emojis/symbols.
    if is_always_genuine(raw_text, norm_text):
        return False, None

    # Reject messages consisting mostly of symbols/emojis/punctuation.
    compact = re.sub(r"\s+", "", raw_stripped)
    alnum_count = sum(ch.isalnum() for ch in compact)
    if alnum_count == 0:
        return True, "mostly_symbols"
    if alnum_count < 2 and len(compact) >= 2:
        return True, "mostly_symbols"
    if alnum_count < 5 and (alnum_count / len(compact)) < 0.4:
        return True, "mostly_symbols"
    if (alnum_count / len(compact)) < 0.25:
        return True, "mostly_symbols"

    return False, None
