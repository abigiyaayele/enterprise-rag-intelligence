"""Text cleaning shared by all file types."""

import re
import unicodedata

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_SPACES = re.compile(r"[ \t\u00a0]+")
_TOKEN = re.compile(r"\w+|[^\w\s]")
# A sentence ends at . ! or ? followed by a space and a capital letter, digit or quote.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def normalize(text: str) -> str:
    """Fix ligatures and odd spaces, and drop control and invisible characters.

    Invisible characters are removed because they can hide instructions from a human reviewer
    or break up words so that a search does not match.
    """
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    return "\n".join(_SPACES.sub(" ", line).strip() for line in text.split("\n")).strip()


def count_tokens(text: str) -> int:
    """Estimate the token count as words plus punctuation marks.

    This is close to a word-piece tokenizer for English, and it keeps chunk boundaries the same
    when the embedding model changes, so experiments compare models and nothing else.
    """
    return len(_TOKEN.findall(text))


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_END.split(text) if part.strip()]
